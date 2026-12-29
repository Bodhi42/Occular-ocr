import hashlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import occular
from occular import handwritten as h
from occular._mc2 import resources as r
from occular._mc2.adapter import decode, _rgb


def test_mc2_optin(monkeypatch):
    assert occular.Settings().handwritten is False
    with pytest.raises(TypeError):
        occular.Settings(handwritten=1)
    with pytest.raises(TypeError):
        occular.ocr("sample", handwritten="False")
    monkeypatch.setitem(sys.modules, "torch", None)
    assert (
        occular.OCRPipeline(handwritten=True, gpu=False).runtime_info()["sessions"]
        == {}
    )
    with pytest.raises(ValueError, match="tables"):
        occular.OCRPipeline(handwritten=True, tables=True)


def test_mc2_device(monkeypatch):
    from occular import _runtime

    monkeypatch.setattr(_runtime, "cuda_unavailable_reason", lambda: "no CUDA")
    auto = occular.OCRPipeline(handwritten=True).runtime_info()
    assert auto["selected_device"] == "cpu" and auto["fallback_reason"] == "no CUDA"
    assert (
        occular.OCRPipeline(handwritten=True, gpu=False).runtime_info()[
            "fallback_reason"
        ]
        is None
    )
    with pytest.raises(_runtime.CUDAUnavailableError, match="no CUDA"):
        occular.OCRPipeline(handwritten=True, strict_gpu=True)


def test_mc2_lines(monkeypatch):
    h.clear_handwritten_cache()
    calls = []

    def load(self):
        calls.append(self)
        return SimpleNamespace(read=lambda xs, n: list(xs))

    monkeypatch.setattr(h.HandwrittenPipeline, "_load_reader", load)
    try:
        assert occular.read_handwritten_lines([], gpu=False) == []
        assert calls == []
        assert occular.read_handwritten_line("А ё", gpu=False) == "А ё"
        assert occular.read_handwritten_lines(["б", "д"], gpu=False) == ["б", "д"]
        assert len(calls) == 1 and calls[0]._page is None
        with pytest.raises(ValueError):
            occular.read_handwritten_lines(["x"], gpu=False, batch_size=0)
        with pytest.raises(TypeError):
            occular.read_handwritten_lines("x", gpu=False)
    finally:
        h.clear_handwritten_cache()


def test_mc2_page(monkeypatch):
    row = dict(
        text="Ё 1",
        footprint=[[0, 0], [3, 0], [3, 3], [0, 3]],
        bbox=[0, 0, 3, 3],
        score=0.8,
        angle=0,
    )
    page = SimpleNamespace(read_page=lambda x: [row])
    monkeypatch.setattr(h.HandwrittenPipeline, "_load_page", lambda self: page)
    pipeline = occular.OCRPipeline(occular.Settings(gpu=False), handwritten=True)
    (record,) = pipeline.process_image("page")
    assert record["quad"] == row["footprint"]
    assert record["confidence"] is None and record["detection_score"] == 0.8
    assert pipeline.get_text("page") == "Ё 1"
    with pytest.raises(ValueError, match="sequentially"):
        pipeline.process_pdf("sample.pdf", workers=2)


def test_mc2_spaces():
    assert decode([[1, 4, 5, 5, 6, 2]], ["ё", " ", "Ё"]) == ["ё Ё"]
    assert _rgb(np.zeros((2, 4), np.uint8)).shape == (2, 4, 3)
    with pytest.raises(TypeError):
        _rgb(np.zeros((0, 0), np.uint8))


def test_mc2_resources(tmp_path, monkeypatch):
    import huggingface_hub

    item = dict(bytes=1, sha256=hashlib.sha256(b"x").hexdigest())
    monkeypatch.setitem(r.BUNDLE, "files", {"alphabet.json": item, r.DETECTOR: item})
    sent = []

    def fetch(repo, key):
        sent.append(key)
        return tmp_path / key.split("/")[-1]

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    with pytest.raises(FileNotFoundError):
        r.verified_folder(tmp_path)
    assert not sent
    path = tmp_path / "alphabet.json"
    path.write_bytes(b"x")
    assert r.verified_folder(None) == tmp_path
    assert sent == [r.PREFIX + "/alphabet.json"]
    path.write_bytes(b"y")
    with pytest.raises(RuntimeError, match="SHA256"):
        r.verified_folder(tmp_path)


def test_manifest_matches_registry():
    from occular.model_files import MODELS

    files = {
        f for v in MODELS.values() for f in v["files"] if f.startswith("handwritten/")
    }
    assert files == {r.PREFIX + "/" + f for f in r.BUNDLE["files"]}
    assert {f for f in r.BUNDLE["files"] if f.endswith(".onnx")} == {
        "detector.onnx",
        "encoder.onnx",
        "step.onnx",
    }


def test_mc2_legacy_and_repair(tmp_path, monkeypatch):
    import huggingface_hub

    (tmp_path / "model.safetensors").touch()
    with pytest.raises(ValueError, match="Legacy"):
        r.verified_folder(tmp_path)
    file = tmp_path / "encoder.onnx"
    file.write_bytes(b"y")
    monkeypatch.setitem(
        r.BUNDLE,
        "files",
        {file.name: dict(bytes=1, sha256=hashlib.sha256(b"x").hexdigest())},
    )
    attempts = []

    def cached(*args, force_download=False, **kwargs):
        attempts.append(force_download)
        if force_download:
            file.write_bytes(b"x")
        return file

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", cached)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(RuntimeError, match="SHA256"):
        r.verified_folder(None)
    monkeypatch.delenv("HF_HUB_OFFLINE")
    assert r.verified_folder(None) == tmp_path
    assert attempts == [False, False, True]


def test_mc2_session_policy(monkeypatch):
    from occular import _runtime as rt

    calls = []

    def fake(path, threads, gpu, strict, *, mc2):
        calls.append((threads, gpu, strict, mc2))
        if gpu:
            raise rt.CUDAUnavailableError("no driver")
        return "cpu"

    monkeypatch.setattr(rt, "cuda_unavailable_reason", lambda: None)
    monkeypatch.setattr(rt, "make_session", fake)
    pipe = h.pipeline("auto", False, num_threads=3)
    assert pipe._session("encoder") == pipe._session("step") == "cpu"
    assert calls == [
        (3, True, True, True),
        (3, False, False, True),
        (3, False, False, True),
    ]
    with pytest.raises(rt.CUDAUnavailableError):
        h.pipeline("auto", True)._session("encoder")

    def oom(*args, **kwargs):
        raise RuntimeError("CUDA OOM")

    monkeypatch.setattr(rt, "make_session", oom)
    with pytest.raises(RuntimeError, match="CUDA OOM"):
        h.pipeline("auto", False)._session("encoder")


def test_mc2_threads_and_retry(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    calls = []

    def load(self):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("bad weights")
        return SimpleNamespace(read=lambda xs, n: xs)

    monkeypatch.setattr(h.HandwrittenPipeline, "_load_reader", load)
    p = h.pipeline(False, False)
    with pytest.raises(RuntimeError, match="bad weights"):
        p.lines(["x"], 1)
    gate = threading.Barrier(4)

    def run(i):
        gate.wait(10)
        return p.lines([i], 1)

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(run, range(4))) == [[i] for i in range(4)]
    assert len(calls) == 2 and p._page is None


def test_mc2_cuda_options(monkeypatch):
    from occular import _runtime as rt

    seen = []

    def factory(path, sess_options, providers, **kwargs):
        seen.append((sess_options.enable_mem_pattern, providers[0][1]))
        return SimpleNamespace(
            get_providers=lambda: ["CUDAExecutionProvider"],
            disable_fallback=lambda: None,
        )

    monkeypatch.setattr(rt.ort, "InferenceSession", factory)
    monkeypatch.setattr(
        rt, "resolve_providers", lambda *args: [("CUDAExecutionProvider", {})]
    )
    rt.make_session("step", gpu=True, mc2=True)
    rt.make_session("printed", gpu=True)
    assert seen == [
        (
            False,
            {"cudnn_conv_use_max_workspace": "0", "gpu_mem_limit": str(3 * 1024**3)},
        ),
        (True, {}),
    ]


def test_mc2_cache_paths(tmp_path, monkeypatch):
    h.clear_handwritten_cache()
    try:
        monkeypatch.setenv("OCCULAR_HANDWRITTEN_DIR", str(tmp_path))
        p = h.pipeline(False, False, shared=True, num_threads=2)
        assert p is h.pipeline(False, False, shared=True, num_threads=2)
        assert p is not h.pipeline(False, False, shared=True, num_threads=3)
        monkeypatch.setenv("OCCULAR_HANDWRITTEN_DIR", str(tmp_path / "other"))
        assert h.pipeline(False, False, shared=True, num_threads=3).local == str(
            tmp_path / "other"
        )
    finally:
        h.clear_handwritten_cache()


@pytest.mark.parametrize("cuda", [False, True])
def test_mc2_releases_detector_workspaces_between_pages(cuda):
    """Changing ROI counts must not accumulate CUDA arena regions."""
    import numpy as np
    from occular._mc2.page import Handwriting

    calls = []

    class Detector:
        def get_providers(self):
            return ["CUDAExecutionProvider" if cuda else "CPUExecutionProvider"]

        def run(self, outputs, feeds, options):
            calls.append(options)
            return np.empty((0, 4)), np.empty(0), np.empty((0, 1, 28, 28))

    engine = Handwriting(None, Detector())
    for w in (32, 44):
        assert not engine.detect(np.zeros((32, w, 3), np.uint8))
    assert len(calls) == 2
    for option in calls:
        if cuda:
            assert option.get_run_config_entry("memory.enable_memory_arena_shrinkage") == "gpu:0"
        else:
            assert option is None
