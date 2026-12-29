"""Device contract. No hardware, network access, weights or actual CUDA failures needed."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from inspect import signature
import json
import os
from threading import Barrier
from types import SimpleNamespace

import pytest

import occular
from occular import OCRPipeline, Settings, _runtime as rt, cli, parallel, pipeline
from occular.registry import Registry


@pytest.mark.parametrize("entry", [occular.ocr, occular.ocr_detailed, OCRPipeline,
                                   pipeline.OCRPipeline, Settings, occular.LayoutDetector])
def test_default(entry):
    assert signature(entry).parameters["gpu"].default == "auto"


@pytest.mark.parametrize("bad", ["true", "gpu", "AUTO", "cpu", "", 0, 1, 2.0, [], None, {}])
def test_no_coercion(bad):
    with pytest.raises(ValueError, match="gpu"):
        Settings(gpu=bad)
    s = Settings()
    s.gpu = bad
    with pytest.raises(ValueError, match="gpu"):
        OCRPipeline(s)
    with pytest.raises(ValueError, match="gpu"):
        occular.ocr("missing.pdf", gpu=bad)


class Session:
    def __init__(self, cuda):
        self.cuda = cuda

    def get_providers(self):
        return (["CUDAExecutionProvider"] if self.cuda else []) + ["CPUExecutionProvider"]

    def get_provider_options(self):
        return {}


@pytest.fixture
def models(monkeypatch):
    calls = []
    monkeypatch.setattr(Registry, "_detector_cache", {})
    monkeypatch.setattr(Registry, "_recognizer_cache", {})
    monkeypatch.setattr(rt, "_warned", False)

    def init(self, *args, gpu=False, strict_gpu=False, **kwargs):
        assert type(gpu) is bool
        assert not gpu or strict_gpu
        calls.append((type(self).__name__, gpu))
        self.session = Session(gpu)
        self.lm = False

    monkeypatch.setattr(occular.DBNetDetectorONNX, "__init__", init)
    monkeypatch.setattr(occular.CRNNRecognizerONNX, "__init__", init)
    return calls


def pipe(gpu="auto", **kw):
    return OCRPipeline(gpu=gpu, reading_order=False, **kw)


def test_force_cpu_never_probes(models, monkeypatch):
    monkeypatch.setattr(rt, "cuda_unavailable_reason", lambda: pytest.fail("CUDA probe"))
    for s in (Settings(gpu=False, reading_order=False),
              Settings(gpu=False, reading_order=False, languages="auto")):
        p = OCRPipeline(Settings(**json.loads(json.dumps(asdict(s)))))
        assert p.runtime_info()["requested_device"] == p.runtime_info()["active_device"] == "cpu"
        assert p.runtime_info()["fallback_reason"] is None
    assert all(not gpu for _, gpu in models)


@pytest.mark.parametrize("strict,gpu", [(True, "auto"), (True, True)])
def test_required_without_driver(models, monkeypatch, strict, gpu):
    monkeypatch.setattr(rt, "cuda_unavailable_reason", lambda: "no_driver")
    with pytest.raises(rt.CUDAUnavailableError, match="no_driver"):
        pipe(gpu, strict_gpu=strict)
    assert not models


def test_hidden_and_retry(monkeypatch, models, capsys):
    monkeypatch.setattr(rt, "_process", {})
    monkeypatch.setattr(rt.ort, "get_available_providers", lambda: ["CUDAExecutionProvider"])
    reasons = iter(["missing library", None])
    monkeypatch.setattr(rt, "_cuda_preflight", lambda: next(reasons))
    for mask in ["", "-1"]:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        p = pipe()
        assert p.runtime_info()["fallback_reason"] == "cuda_devices_hidden"
        assert p._pipeline._init_kwargs["gpu"] is False
        assert not capsys.readouterr().err
    for _ in range(2):
        assert pipe(True).runtime_info()["gpu_requested"] is True
    assert capsys.readouterr().err.count("Running on CPU") == 1
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert pipe().runtime_info()["fallback_reason"] == "missing library"
    assert pipe().runtime_info()["active_device"] == "cuda"
    assert pipe().runtime_info()["fallback_reason"] is None


@pytest.mark.parametrize("order", [(False, "auto", True, False), ("auto", False, "auto"),
                                   (True, "auto", True)])
def test_distinct_requests_share_only_compatible_models(models, monkeypatch, order):
    monkeypatch.setattr(rt, "cuda_unavailable_reason", lambda: None)
    pipes = [pipe(x) for x in order]
    for x, p in zip(order, pipes):
        state = p.runtime_info()
        assert state["requested_device"] == {True: "cuda", False: "cpu", "auto": "auto"}[x]
        assert state["active_device"] == ("cpu" if x is False else "cuda")
        assert p._pipeline._init_kwargs["gpu"] is (x is not False)
        assert parallel.select_workers(p._pipeline, 4, 2) == 2
        if x is not False:
            assert parallel.select_workers(p._pipeline, 4, None) == 1
    assert len(models) == 2 * len({v is not False for v in order})


def test_concurrent_cpu_and_auto(models, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(rt.ort, "get_available_providers", lambda: ["CUDAExecutionProvider"])
    monkeypatch.setattr(rt, "_process", {})
    hits = []
    monkeypatch.setattr(rt, "_cuda_preflight", lambda: hits.append(1))
    ready = Barrier(8)

    def start(i):
        ready.wait(5)
        return pipe("auto" if i % 2 else False)

    with ThreadPoolExecutor(8) as pool:
        pipes = list(pool.map(start, range(8)))
    assert hits == [1]
    assert len(models) == 4
    assert [p._pipeline.gpu for p in pipes] == [False, True] * 4


def test_no_second_chance_after_first_model(monkeypatch, models):
    monkeypatch.setattr(rt, "cuda_unavailable_reason", lambda: None)

    def bad(self, *a, **opts):
        raise rt.CUDAUnavailableError("second model")

    monkeypatch.setattr(occular.CRNNRecognizerONNX, "__init__", bad)
    with pytest.raises(rt.CUDAUnavailableError, match="second model"):
        pipe()
    assert models == [("DBNetDetectorONNX", True)]


def test_no_retry_on_model_or_inference_errors(monkeypatch):
    monkeypatch.setattr(rt, "cuda_unavailable_reason", lambda: None)
    for error in (RuntimeError("CUDA out of memory"), MemoryError(), ValueError("bad ONNX graph"),
                  FileNotFoundError("weights"), TypeError("plugin")):
        calls = []

        def fail(cuda):
            calls.append(cuda)
            raise error

        with pytest.raises(type(error)) as exc:
            rt.DeviceChoice("auto", False).first(fail)
        assert exc.value is error and calls == [True]


def test_first_session_internal_fallback(monkeypatch, models):
    monkeypatch.setattr(rt, "cuda_unavailable_reason", lambda: None)
    attempts = []

    def detector(self, gpu, **kw):
        attempts.append(gpu)
        if gpu:
            raise rt.CUDAUnavailableError("CUDA session inactive")
        self.session = Session(False)

    monkeypatch.setattr(occular.DBNetDetectorONNX, "__init__", detector)
    p = pipe()
    info = p.runtime_info()
    assert info["fallback_reason"] == "CUDA session inactive"
    assert info["selected_device"] == info["active_device"] == "cpu"
    assert attempts == [True, False]
    assert models == [("CRNNRecognizerONNX", False)]
    assert pipeline.OCRPipeline(**p._pipeline._init_kwargs).gpu is False
    assert attempts == [True, False]


def test_no_ort_constructor_retry(monkeypatch, capsys):
    monkeypatch.setattr(rt.ort, "get_available_providers", lambda: ["CUDAExecutionProvider"])
    monkeypatch.setattr(rt, "_preloaded", True)
    tries = []

    def broken(self, *args, **kw):
        tries.append(1)
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(rt.ort.InferenceSession, "_create_inference_session", broken)
    with pytest.raises(RuntimeError, match="out of memory"):
        rt.make_session("broken.onnx", gpu=True)
    assert tries == [1]
    assert not capsys.readouterr().out


def test_custom_plugins_receive_no_new_options(monkeypatch):
    monkeypatch.setattr(rt, "cuda_unavailable_reason", lambda: "no driver")
    monkeypatch.setitem(Registry._detectors, "custom", lambda: object())
    monkeypatch.setitem(Registry._recognizers, "legacy-onnx",
                        lambda num_threads, gpu, lm: SimpleNamespace(gpu=gpu))
    p = pipe(detector="custom", recognizer="legacy-onnx")
    assert p._pipeline.recognizer.gpu is False
    assert not parallel.can_use_processes(p._pipeline)


def test_diagnostics_include_mixed_components_without_initializing(models, monkeypatch):
    monkeypatch.setattr(rt, "cuda_unavailable_reason", lambda: None)
    p = pipe(languages="auto")
    p._pipeline._tables = SimpleNamespace(_merge_cpu=Session(False))
    assert p.runtime_info()["active_device"] == "mixed"
    assert set(p.runtime_info()["sessions"]) == {"table.merge_cpu", "detector"}
    assert len(models) == 1


@pytest.mark.parametrize("flags,expected", [([], "auto"), (["--cpu"], False), (["--gpu"], True),
                                           (["--strict-gpu"], "auto"), (["--gpu", "--strict-gpu"], True)])
def test_cli_modes(monkeypatch, tmp_path, capsys, flags, expected):
    path = tmp_path / "one.png"
    path.touch()
    seen = []

    def create(**opts):
        seen.append(opts)
        print("simulated ORT preload diagnostic")
        return SimpleNamespace(process_image=lambda _: [])

    monkeypatch.setattr(occular, "OCRPipeline", create)
    monkeypatch.setattr("sys.argv", ["ocr", str(path), "--json"] + flags)
    cli.main()
    assert json.loads(capsys.readouterr().out) == []
    assert seen[0]["gpu"] == expected
    assert seen[0]["strict_gpu"] == ("--strict-gpu" in flags)


@pytest.mark.parametrize("flag", ["--gpu", "--strict-gpu"])
def test_cli_conflicting_flags(monkeypatch, flag):
    monkeypatch.setattr("sys.argv", ["ocr", "dummy", "--cpu", flag])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("status", [35, 100, 803, 804])
def test_driver_failure_only_during_initialization(monkeypatch, status):
    monkeypatch.setattr(rt, "cuda_unavailable_reason", lambda: None)
    monkeypatch.setattr(rt.ort, "get_available_providers", lambda: ["CUDAExecutionProvider"])
    monkeypatch.setattr(rt, "_preloaded", True)
    calls = []

    def build(path, providers, **kw):
        calls.append(providers)
        if providers != ["CPUExecutionProvider"]:
            raise RuntimeError(f"CUDA failure {status}: driver initialization")
        return Session(False)

    monkeypatch.setattr(rt.ort, "InferenceSession", build)
    choice = rt.DeviceChoice("auto", False)
    s = choice.first(lambda gpu: rt.make_session("x.onnx", gpu=gpu, strict_gpu=gpu))
    assert not rt.session_on_gpu(s)
    assert len(calls) == 2 and str(status) in choice.reason
    with pytest.raises(rt.CUDAUnavailableError) as e:
        rt.DeviceChoice("auto", True).first(lambda gpu: rt.make_session("x.onnx", gpu=gpu, strict_gpu=gpu))
    assert isinstance(e.value.__cause__, RuntimeError)


@pytest.mark.parametrize("platform,soname", [("linux", "libcudnn.so.9"), ("win32", "cudnn64_9.dll")])
def test_cuda_provider_can_load_without_cudnn(monkeypatch, tmp_path, platform, soname):
    # ORT 1.31 can report a working CUDA session until the first DBNet convolution.
    import ctypes
    capi = tmp_path / "capi"
    capi.mkdir()
    for name in ("libonnxruntime_providers_cuda.so", "onnxruntime_providers_cuda.dll"):
        (capi / name).touch()
    monkeypatch.setattr(rt.ort, "__file__", str(tmp_path / "__init__.py"))
    monkeypatch.setattr(rt, "_preloaded", True)
    missing = []

    def load(name, **kw):
        if name == soname:
            missing.append(name)
            raise OSError("missing cuDNN")
        return object()

    monkeypatch.setattr(ctypes, "CDLL", load)
    monkeypatch.setattr(ctypes, "WinDLL", load, raising=False)
    with monkeypatch.context() as m:
        m.setattr(rt.sys, "platform", platform)
        reason = rt._cuda_preflight()
    assert missing == [soname]
    assert reason.startswith("cudnn_unavailable")
