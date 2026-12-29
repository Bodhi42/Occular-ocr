"""Experimental MC2 inference. No model resolution on the printed path."""
from contextlib import closing
import os
import threading
from typing import List

from ._lazy import lazy_attr, get_or_load
from .settings import GPU, validate_gpu

_cache = {}


def clear_handwritten_cache():
    """Release short-call MC2 references. Live OCRPipeline instances remain valid."""
    global _cache
    _cache = {}


class HandwrittenPipeline:
    """One device decision for the encoder, decoder step and lazy page detector."""

    def __init__(self, gpu, strict, local, num_threads):
        from ._runtime import DeviceChoice
        self._choice = DeviceChoice(gpu, strict)
        self.local = local
        self.num_threads = num_threads
        self._lock = threading.RLock()
        self._reader = self._page = None

    @property
    def gpu(self):
        return self._choice.gpu

    def _session(self, path):
        from ._runtime import make_session
        return self._choice.first(
            lambda cuda: make_session(path, self.num_threads, cuda, cuda, mc2=True)
        )

    def _load_reader(self):
        from ._mc2.resources import verified_folder
        from ._mc2.adapter import MC2Reader
        root = verified_folder(self.local)
        return MC2Reader(root, self._session(root / "encoder.onnx"),
                         self._session(root / "step.onnx"))

    def _load_page(self):
        from ._mc2.resources import verified_folder, DETECTOR
        from ._mc2.page import Handwriting
        reader = lazy_attr(self, "_reader", self._load_reader)
        root = verified_folder(self.local, detector=True)
        return Handwriting(reader, self._session(root / DETECTOR))

    def lines(self, crops, batch_size):
        if isinstance(crops, (str, bytes, os.PathLike)) or hasattr(crops, "ndim"):
            raise TypeError("Wrap a single line in a list or call read_handwritten_line")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        items = list(crops)
        if not items:
            return []
        with self._lock:
            return lazy_attr(self, "_reader", self._load_reader).read(items, batch_size)

    def process_image(self, image_path):
        with self._lock:
            page = lazy_attr(self, "_page", self._load_page)
            rows = page.read_page(image_path)
        return [dict(text=r["text"], quad=r["footprint"], bbox=r["bbox"],
                     detection_score=r["score"], confidence=None, angle=r["angle"]) for r in rows]

    def process_pdf(self, pdf_path, dpi=300, force_ocr=False, workers=None):
        from .pipeline import OCRPipeline, pymupdf
        if workers not in (None, 1):
            raise ValueError("MC2 processes PDFs sequentially. Use workers=1.")
        results = []
        with closing(pymupdf().open(str(pdf_path))) as doc:
            for number, page in enumerate(doc, 1):
                rgb = OCRPipeline._render_page(page, dpi)
                lines = self.process_image(rgb[:, :, ::-1].copy())
                results.append(dict(page=number, method="handwritten", results=lines))
        return results

    def runtime_info(self):
        from ._runtime import ort, session_on_gpu
        with self._lock:
            models = {}
            if self._reader is not None:
                models.update(encoder=self._reader.enc, step=self._reader.step)
            if self._page is not None:
                models["detector"] = self._page.detector
            sessions = {k: {"providers": v.get_providers(), "cuda": session_on_gpu(v),
                             "options": v.get_provider_options().get("CUDAExecutionProvider", {})}
                        for k, v in models.items()}
            devices = {"cuda" if v["cuda"] else "cpu" for v in sessions.values()}
            req = self._choice.request
            return dict(requested_device="auto" if req == "auto" else ("cuda" if req else "cpu"),
                        selected_device="cuda" if self.gpu else "cpu",
                        active_device="mixed" if len(devices) > 1 else next(iter(devices), "unknown"),
                        fallback_reason=self._choice.reason, sessions=sessions,
                        strict_gpu=self._choice.strict, num_threads=self.num_threads,
                        version=ort.__version__, available=ort.get_available_providers(),
                        decoder={"active": "mc2" if self._reader is not None else None},
                        torch_version=None, detector_loaded=self._page is not None)


def pipeline(gpu, strict_gpu, *, shared=False, num_threads=None, **options):
    from ._mc2.resources import local_root
    validate_gpu(gpu, strict_gpu)
    invalid = [name for name, value in options.items() if value]
    if invalid:
        raise ValueError("MC2 cannot be combined with printed OCR options: " + ", ".join(invalid))
    from .settings import Settings
    threads = Settings(num_threads=num_threads).resolved_threads()
    local = local_root()
    if not shared:
        return HandwrittenPipeline(gpu, strict_gpu, local, threads)
    key = (os.getpid(), gpu, strict_gpu, local, threads)
    return get_or_load(_cache, key, lambda: HandwrittenPipeline(gpu, strict_gpu, local, threads), limit=1)


def read_handwritten_lines(crops, *, batch_size: int = 8, gpu: GPU = "auto",
                           strict_gpu: bool = False, num_threads=None) -> List[str]:
    """Read ordered line paths or uint8 grayscale/BGR arrays, without page detection."""
    return pipeline(gpu, strict_gpu, shared=True, num_threads=num_threads).lines(crops, batch_size)


def read_handwritten_line(crop, *, gpu: GPU = "auto", strict_gpu: bool = False, num_threads=None) -> str:
    """Read one pre-cropped handwritten line without a detector."""
    return read_handwritten_lines([crop], gpu=gpu, strict_gpu=strict_gpu, num_threads=num_threads)[0]
