"""Synthetic model errors and first-use races. No weights or downloads."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace as NS

import numpy as np
import pytest

from occular import _decoder_backend as backend, _langid, model_files
from occular.decoder_lm import LMDecoder
from occular.multilingual import MultilingualRouter
from occular.orientation_resolve import resolve_region, resolve_regions
from occular.recognizer_onnx import CRNNRecognizerONNX as Rec


def test_legacy_extension(monkeypatch):
    legacy = NS(__version__="0.2.0", Decoder=NS(from_npz=lambda: None))
    monkeypatch.setattr(backend, "import_module", lambda name: legacy)
    with pytest.warns(RuntimeWarning):
        assert backend.native_module("auto") is None
    with pytest.raises(backend.DecoderUnavailableError):
        backend.native_module("rust")


def page(n):
    return np.zeros((6, 15 * n, 3), np.uint8), [
        NS(local_angle_deg=0, aspect_ratio=3, bbox_xyxy=(15 * i, 0, 15 * (i + 1), 6))
        for i in range(n)
    ]


def fake(output, lm=True):
    rec = Rec.__new__(Rec)
    rec.lm, rec.vocab, rec.input_name = lm, ["A"], "x"
    rec.session = NS(run=lambda *args: [output])
    decoder = LMDecoder.__new__(LMDecoder)
    decoder.chars = rec.vocab
    decoder.native = NS(decode_batch_greedy=lambda a: [("A", -0.1, "A")] * len(a))
    decoder.lock_codes = False
    rec._lm_decoder = decoder
    return rec


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("lm", [True, False])
@pytest.mark.parametrize("issue", ["nan", "inf", "-inf", "rank", "classes", "batch"])
def test_bad_output_never_empty(n, lm, issue):
    x = np.zeros((n, 4, 2), np.float32)
    if issue == "rank":
        x = x[:, 0]
    elif issue == "classes":
        x = x[:, :, :1]
    elif issue == "batch":
        x = np.zeros((n + 1, 4, 2), np.float32)
    else:
        x[-1, -1, 0] = float(issue)
    img, regs = page(n)
    with pytest.raises(ValueError, match="logits"):
        resolve_regions(img, regs, fake(x, lm))


@pytest.mark.parametrize("n", [1, 2])
def test_short_decode(n):
    img, regs = page(n)
    rec = fake(np.zeros((n, 2, 2), np.float32))
    rec._lm_decoder.native.decode_batch_greedy = lambda x: []
    with pytest.raises(backend.DecoderInferenceError):
        resolve_regions(img, regs, rec)


def test_flip_failure_propagates():
    img, regs = page(1)
    calls = iter([[("42", 0.4)], RuntimeError("flip failed")])

    def recognize(*_):
        res = next(calls)
        if isinstance(res, Exception):
            raise res
        return res

    with pytest.raises(RuntimeError, match="flip failed"):
        resolve_region(img, regs[0], NS(recognize=recognize))


def test_langid_not_published_early(monkeypatch):
    router = MultilingualRouter()
    started, release, entered = Event(), Event(), Event()
    created = []

    def delayed(path):
        created.append(path)
        started.set()
        assert release.wait(10)
        return NS(models={"uk": {}}, identify=lambda *_: "uk")

    monkeypatch.setattr(model_files, "ensure_weight", lambda _: "fixture")
    monkeypatch.setattr(_langid, "LangID", delayed)

    def detect():
        entered.set()
        return router._detect("мова", {"uk", "ru"})

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(detect)
        assert started.wait(5)
        entered.clear()
        second = pool.submit(detect)
        try:
            assert entered.wait(5)
            from concurrent.futures import wait

            wait([second], timeout=0.15)
        finally:
            release.set()
    assert [first.result(), second.result()] == ["uk", "uk"]
    assert created == ["fixture"]


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize(
    "error",
    [
        MemoryError(),
        RuntimeError("CUDA out of memory"),
        OSError("device"),
        ValueError("late model"),
    ],
)
def test_model_exception_identity(n, error):
    img, regs = page(n)
    rec = fake(None)

    def fail(*args):
        raise error

    rec.session.run = fail
    with pytest.raises(type(error)) as caught:
        resolve_regions(img, regs, rec)
    assert caught.value is error


def test_empty_and_degenerate(monkeypatch):
    img, regs = page(1)
    rec = fake(np.empty((1, 0, 2), "f"), False)
    assert resolve_region(img, regs[0], rec).text == ""
    regs[0].bbox_xyxy = (np.nan, 0, 1, 1)
    assert resolve_regions(img, regs, rec)[0].text == ""
    assert resolve_regions(img, [], rec) == []


def test_bad_decoder_and_chaining():
    rec = fake(None)
    d = rec._lm_decoder
    d.native = None
    d.beam_width = 1

    def broken(*a, **kw):
        raise ArithmeticError("beam failed")

    d.decoder = NS(decode_beams=broken)
    with pytest.raises(backend.DecoderInferenceError) as caught:
        d.decode_many([np.zeros((1, 2, 2))])
    assert isinstance(caught.value.__cause__, ArithmeticError)
    d.native = NS(decode_batch_greedy=lambda x: [("text", np.nan, "")])
    with pytest.raises(backend.DecoderInferenceError):
        d.decode_many([np.zeros((1, 2, 2))])


@pytest.mark.parametrize("mode", ["python", "auto"])
def test_bad_lm(tmp_path, mode):
    lm = tmp_path / "model.npz"
    words = tmp_path / "vocab"
    words.write_text("A")
    arrays = {
        key + str(i): np.zeros(2, dt)
        for key, dt in (("k", "u8"), ("lp", "f4"), ("bo", "f4"))
        for i in range(1, 5)
    }
    arrays["lp4"][0] = np.inf
    np.savez(lm, **arrays)
    with pytest.raises(backend.DecoderLoadError) as caught:
        LMDecoder("A", lm_files=(lm, words), decoder=mode)
    assert isinstance(caught.value.__cause__, ValueError)


@pytest.mark.parametrize("process", [True, False])
def test_pdf_propagates_worker_error(monkeypatch, tmp_path, process):
    from occular import pipeline, parallel

    p = pipeline.OCRPipeline.__new__(pipeline.OCRPipeline)
    p.num_threads = 2
    path = tmp_path / "a.pdf"
    with pipeline.pymupdf().open() as doc:
        doc.new_page()
        doc.new_page()
        doc.save(str(path))

    def fail(*a):
        raise RuntimeError("worker")

    monkeypatch.setattr(parallel, "can_use_processes", lambda p: process)
    monkeypatch.setattr(parallel, "processes_safe", lambda: True)
    monkeypatch.setattr(parallel, "run_tasks", lambda *a: [[], RuntimeError("worker")])
    p._render_and_ocr_page = fail
    with pytest.raises(RuntimeError, match="worker"):
        p.process_pdf(path, workers=2, force_ocr=True)


def test_unwarp_does_not_mask_second_pass_error():
    from occular.pipeline import OCRPipeline

    p = OCRPipeline.__new__(OCRPipeline)
    p.deskew = p.orientation = p.tables = p._unwarp_always = False
    p._unwarp_model = "present"
    p._unwarp = NS(unwarp=lambda im: "dewarped")
    p._load_image = lambda path: path

    def ocr(page):
        if page == "dewarped":
            raise RuntimeError("second pass")
        return []

    p._ocr_page = ocr
    with pytest.raises(RuntimeError, match="second pass"):
        p.process_image("input")


def test_structural_validation():
    from occular._validation import detections, recognized, tensor

    with pytest.raises(ValueError):
        detections(np.ones((1, 2), int), np.ones((1, 2, 4)), np.ones((1, 1)))
    with pytest.raises(ValueError):
        tensor("order", np.array([np.inf]), (1,))
    with pytest.raises(ValueError):
        recognized([("", np.nan)], 1)
    with pytest.raises(ValueError):
        recognized([], 1)


@pytest.mark.parametrize(
    "languages", [["ru"], ["en"], ["ru", "en"], None, ["ru", "uk"]]
)
@pytest.mark.parametrize(
    "gpu, arch", [(True, "svtr_lcnet"), (False, "svtr_lcnet"), (True, "svtr_t")]
)
def test_static_router_batch_gate(languages, gpu, arch, monkeypatch):
    from occular.multilingual import MultilingualRecognizer
    from occular import pipeline, orientation_resolve as resolve

    rec = Rec.__new__(Rec)
    rec.family = "ru"
    rec.arch = arch
    rec.session = NS(get_providers=lambda: ["CUDAExecutionProvider"])
    router = MultilingualRecognizer(languages=languages)
    router._router._ru_rec = rec
    p = pipeline.OCRPipeline.__new__(pipeline.OCRPipeline)
    p.recognizer = router
    p.gpu = gpu
    p.detector = NS(detect_regions=lambda _: [NS(oriented_quad=np.zeros((4, 2)))])
    result = NS(
        text="test", confidence=1.0, orientation_deg=0, layout_type="horizontal"
    )
    used = []

    def batch(im, regions, r):
        assert r is rec
        used.append(True)
        return [result]

    monkeypatch.setattr(resolve, "resolve_regions", batch)
    monkeypatch.setattr(resolve, "resolve_region", lambda *a: result)
    assert p._ocr_whole_oriented(None)[0]["text"] == "test"
    assert bool(used) == bool(
        gpu and arch == "svtr_lcnet" and languages and "uk" not in languages
    )
