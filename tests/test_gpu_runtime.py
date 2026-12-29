"""GPU failure paths without requiring hardware or model downloads."""

from types import SimpleNamespace

import numpy as np
import pytest

from occular import OCRPipeline, _runtime as rt
from occular.orientation_resolve import resolve_region


def test_strict_requires_gpu():
    with pytest.raises(ValueError, match="requires gpu"):
        OCRPipeline(gpu=False, strict_gpu=True)


def test_missing_provider(monkeypatch):
    monkeypatch.setattr(
        rt.ort, "get_available_providers", lambda: ["CPUExecutionProvider"]
    )
    monkeypatch.setattr(rt, "_warned", False)
    assert rt.resolve_providers(True) == ["CPUExecutionProvider"]
    with pytest.raises(rt.CUDAUnavailableError):
        rt.resolve_providers(True, True)


@pytest.mark.parametrize("cuda", [False, True])
def test_session_not_advertisement(monkeypatch, cuda):
    providers = ["CPUExecutionProvider"]
    if cuda:
        providers.insert(0, "CUDAExecutionProvider")
    calls = []
    fake = SimpleNamespace(
        get_providers=lambda: providers, disable_fallback=lambda: calls.append(True)
    )
    monkeypatch.setattr(
        rt.ort, "get_available_providers", lambda: ["CUDAExecutionProvider"]
    )
    monkeypatch.setattr(rt, "_preloaded", True)
    monkeypatch.setattr(rt, "_warned", False)
    monkeypatch.setattr(rt.ort, "InferenceSession", lambda *a, **kw: fake)
    assert rt.make_session("dummy", gpu=True) is fake
    if cuda:
        assert rt.make_session("dummy", gpu=True, strict_gpu=True) is fake
        assert calls == [True, True]  # No inference retry even after a non-strict startup.
    else:
        with pytest.raises(rt.CUDAUnavailableError, match="dummy"):
            rt.make_session("dummy", gpu=True, strict_gpu=True)


@pytest.mark.parametrize(
    "exc",
    [
        MemoryError(),
        RuntimeError("CUDA out of memory"),
        rt.CUDAUnavailableError("lazy model"),
    ],
)
def test_oom_is_not_empty_text(exc):
    def fail(*args):
        raise exc

    reg = SimpleNamespace(local_angle_deg=0, aspect_ratio=3, bbox_xyxy=(0, 0, 12, 5))
    with pytest.raises(type(exc)):
        resolve_region(np.ones((5, 12, 3)), reg, SimpleNamespace(recognize=fail))


def test_runtime_info_does_not_create_lazy_models():
    cpu = SimpleNamespace(
        get_providers=lambda: ["CPUExecutionProvider"], get_provider_options=lambda: {}
    )
    router = SimpleNamespace(_ru_rec=None, _cyr_rec=SimpleNamespace(session=cpu))
    p = SimpleNamespace(
        recognizer=SimpleNamespace(_router=router),
        detector=None,
        _block_order=None,
        _layout=None,
        _orient=None,
        _unwarp=None,
        _tables=None,
        gpu=True,
        strict_gpu=False,
    )
    assert rt.runtime_info(p)["sessions"] == {
        "recognizer.cyr": {
            "providers": ["CPUExecutionProvider"],
            "cuda": False,
            "options": {},
        }
    }


def test_layout_session_reuse(monkeypatch, tmp_path):
    monkeypatch.setattr(rt, "_layout_cache", {})
    monkeypatch.setattr(
        rt,
        "make_session",
        lambda *a: SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider"]),
    )
    path = tmp_path / "layout.onnx"
    path.write_bytes(b"test")
    a = rt.layout_session(path, 4, True, False)
    assert rt.layout_session(path, 4, True, False) is a
    assert rt.layout_session(path, 4, True, True) is not a
    assert rt.layout_session(path, 8, True, True) is not a
    assert len(rt._layout_cache) == 2
    monkeypatch.setattr(rt, "session_on_gpu", lambda s: False)
    assert rt.layout_session(path, 1, True, False) is not rt.layout_session(
        path, 1, True, False
    )


@pytest.mark.parametrize("active,expected", [(True, False), (False, True)])
def test_pdf_auto_uses_actual_detector(monkeypatch, active, expected):
    from occular import pipeline, parallel

    instance = pipeline.OCRPipeline.__new__(pipeline.OCRPipeline)
    instance.gpu = True
    instance.detector = SimpleNamespace(
        session=SimpleNamespace(
            get_providers=lambda: [
                "CUDAExecutionProvider" if active else "CPUExecutionProvider"
            ]
        )
    )
    doc = SimpleNamespace(close=lambda: None)

    class Doc:
        def __len__(self):
            return 5

        close = staticmethod(doc.close)

    monkeypatch.setattr(
        pipeline, "pymupdf", lambda: SimpleNamespace(open=lambda path: Doc())
    )
    called = []
    monkeypatch.setattr(parallel, "auto_workers", lambda n: called.append(n) or 1)
    instance._render_and_ocr_page = lambda path, page, dpi: page
    assert instance.process_pdf(__file__, force_ocr=True) == list(range(5))
    assert bool(called) == expected
