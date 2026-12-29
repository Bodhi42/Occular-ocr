"""Coordinate the first request instead of depending on scheduler luck."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from types import SimpleNamespace as NS
import gc
import weakref
import pytest
from occular import OCRPipeline, _lazy, _runtime, model_files, _langid
from occular.multilingual import MultilingualRouter
from occular.registry import Registry, _cached


@pytest.mark.parametrize("n", [2, 4, 8])
@pytest.mark.parametrize("shared", [False, True])
def test_concurrent_pipeline(monkeypatch, n, shared):
    import occular.orientation as orientation

    counts = []

    class Detector:
        def __init__(self, **kwargs):
            counts.append("det")

        def detect(self, image):
            return []

    class Rec:
        def __init__(self, **kwargs):
            counts.append("rec")

        def recognize(self, *a):
            return []

    class Ori:
        def __init__(self, **kwargs):
            counts.append("ori")

        def correct(self, image):
            return image, 0, 1

    monkeypatch.setattr(Registry, "_detector_cache", {})
    monkeypatch.setattr(Registry, "_recognizer_cache", {})
    monkeypatch.setitem(Registry._detectors, "dbnet-onnx", Detector)
    monkeypatch.setitem(Registry._recognizers, "crnn-onnx", Rec)
    monkeypatch.setattr(orientation, "OrientationDetector", Ori)

    def new():
        p = OCRPipeline(orientation=True, deskew=False, reading_order=False)
        p._pipeline._load_image = lambda im: im
        return p

    p = new() if shared else None
    barrier = Barrier(n, timeout=5)

    def call(_):
        barrier.wait()
        q = p or new()
        assert q.process_image("fake") == []
        return q

    with ThreadPoolExecutor(n) as pool:
        pipes = list(pool.map(call, range(n)))
    assert counts.count("rec") == counts.count("det") == 1
    assert counts.count("ori") == (1 if shared else n)
    assert all(q._pipeline.recognizer is pipes[0]._pipeline.recognizer for q in pipes)


def test_shared_failure_and_retry(monkeypatch):
    joined, release, started = Event(), Event(), Event()

    class Observable(_lazy.Future):
        def result(self, *args, **kw):
            joined.set()
            return super().result(timeout=5)

    monkeypatch.setattr(_lazy, "Future", Observable)
    r = MultilingualRouter()
    calls = []

    def build(path):
        calls.append(1)
        if len(calls) == 1:
            started.set()
            assert release.wait(5)
            raise OSError("corrupted pickle")
        return object()

    monkeypatch.setattr(model_files, "ensure_weight", lambda x: x)
    monkeypatch.setattr(_langid, "LangID", build)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(r._get_langid)
        assert started.wait(5)
        second = pool.submit(r._get_langid)
        try:
            assert joined.wait(5)
        finally:
            release.set()
        for task in (first, second):
            with pytest.raises(OSError, match="corrupted"):
                task.result()
    assert r._get_langid() is r._get_langid()
    assert len(calls) == 2


def test_keys_and_diagnostics(monkeypatch):
    r = MultilingualRouter()
    barrier = Barrier(3, timeout=5)
    release = Event()
    loads = []

    def build(lang):
        loads.append(lang)
        barrier.wait()
        assert release.wait(5)
        return NS(backend="python")

    monkeypatch.setattr(r, "_new_lm", build)
    obj = NS(
        recognizer=NS(_router=r),
        detector=None,
        _layout=None,
        _block_order=None,
        _orient=None,
        _unwarp=None,
        _tables=None,
        gpu=False,
        strict_gpu=False,
    )
    with ThreadPoolExecutor(4) as pool:
        fs = [pool.submit(r._cyr_lm, key) for key in ["uk", "kk", "uk", "kk"]]
        barrier.wait()
        try:
            assert _runtime.runtime_info(obj)["decoder"]["active"] == "pending"
        finally:
            release.set()
        results = [f.result() for f in fs]
    assert results[0] is results[2] and results[1] is results[3]
    assert sorted(loads) == ["kk", "uk"]
    assert _runtime.runtime_info(obj)["decoder"]["languages"] == {
        "kk": "python",
        "uk": "python",
    }


def test_recursive_init_and_bounded_cache(monkeypatch):
    cache = {}

    def cycle():
        return _lazy.get_or_load(cache, 1, cycle)

    with pytest.raises(RuntimeError, match="Recursive"):
        cycle()
    for i in range(30):
        _cached(cache, "model", NS, dict(i=i))
    assert len(cache) == 8
    monkeypatch.setenv("OCCULAR_NATIVE_DECODER", "0")
    a = _cached(cache, "model", NS, {})
    monkeypatch.delenv("OCCULAR_NATIVE_DECODER")
    assert _cached(cache, "model", NS, {}) is not a


def test_session_lifecycle(monkeypatch, tmp_path):
    class Session:
        pass

    monkeypatch.setattr(_runtime, "make_session", lambda *a: Session())
    path = tmp_path / "model"
    path.touch()
    s = _runtime.shared_session(path, 2, False)
    ref = weakref.ref(s)
    assert s is _runtime.shared_session(path, 2, False)
    assert s is not _runtime.shared_session(path, 4, False)
    del s
    gc.collect()
    assert ref() is None


def test_cuda_block_order_shared_session(monkeypatch):
    """Two pipeline wrappers may use the same CUDA session, even after warmup."""
    import numpy as np
    from occular.layout_order_model import BlockOrderModel

    ready, entered, release, overlap = (Event() for _ in range(4))

    class Session:
        def get_providers(self):
            return ["CUDAExecutionProvider"]

        def run(self, names, inputs):
            if ready.is_set() and not release.is_set():
                overlap.set()
            ready.set()
            assert release.wait(5)
            return [np.zeros((1, 2, 2), "f")] * 2

    session = Session()
    monkeypatch.setattr(_runtime, "layout_session", lambda *a: session)
    monkeypatch.setattr(model_files, "ensure_weight", lambda path: path)
    a, b = BlockOrderModel(gpu=True), BlockOrderModel(gpu=True)

    def call(model):
        if model is b:
            entered.set()
        return model.order_units(np.zeros((2, 12)), np.array([1, 2]))

    with ThreadPoolExecutor(2) as pool:
        one = pool.submit(call, a)
        assert ready.wait(5)
        two = pool.submit(call, b)
        try:
            assert entered.wait(5)
            assert not overlap.wait(0.2)
        finally:
            release.set()
        assert one.result() == two.result()
