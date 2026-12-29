"""Simulated private API changes. No driver, model or GPU required."""
import ctypes
import importlib.util
import sys
from types import SimpleNamespace

import pytest

from occular import _runtime as rt


@pytest.mark.parametrize("version", ["12.2", "13.0"])
@pytest.mark.parametrize("api", ["missing", "keyword", "strings"])
def test_private_api_drift(monkeypatch, tmp_path, capsys, version, api):
    windows = sys.platform == "win32"
    major = version.split(".")[0]
    stub = SimpleNamespace(__file__=str(tmp_path / "onnxruntime" / "__init__.py"),
                           cuda_version=version,
                           preload_dlls=lambda: pytest.fail("public preload masks allocation errors"))
    if api == "keyword":
        stub._get_nvidia_dll_paths = lambda *, windows: []
    if api == "strings":
        stub._get_nvidia_dll_paths = lambda windows: ["nvidia/lib/fake.so"]
    monkeypatch.setattr(rt, "ort", stub)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    calls = []
    monkeypatch.setattr(ctypes, "CDLL", calls.append)
    rt._preload()
    if windows:
        assert calls[:2] == ["cublasLt64_" + major + ".dll", "cublas64_" + major + ".dll"]
        assert "cudnn64_9.dll" in calls
    else:
        assert calls[:2] == ["libcublasLt.so." + major, "libcublas.so." + major]
        assert "libcudnn.so.9" in calls
    assert not capsys.readouterr().out


@pytest.mark.parametrize("failure", [MemoryError(), OSError(12, "ENOMEM"), RuntimeError("CUDA out of memory")])
def test_drift_resource_errors(monkeypatch, failure):
    def loader(*args):
        raise failure

    monkeypatch.setattr(rt, "ort", SimpleNamespace(__file__=__file__, cuda_version="13.0",
                                                   preload_dlls=lambda: None))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(ctypes, "CDLL", loader)
    with pytest.raises(type(failure)) as caught:
        rt._preload()
    assert caught.value is failure


def test_unknown_generation_does_not_guess(monkeypatch):
    monkeypatch.setattr(rt, "ort", SimpleNamespace(cuda_version="99.0", preload_dlls=lambda: None))
    assert not list(rt._preload_paths(False))


def test_helper_failure_propagates(monkeypatch):
    def crash(windows):
        raise TypeError("internal error")

    monkeypatch.setattr(rt.ort, "_get_nvidia_dll_paths", crash, raising=False)
    with pytest.raises(TypeError, match="internal error"):
        rt._preload_paths(False)


@pytest.mark.parametrize("windows", [True, False])
def test_wheel_layouts(monkeypatch, windows):
    for major in ("12", "13"):
        monkeypatch.setattr(rt, "ort", SimpleNamespace(cuda_version=major + ".0",
                                                       preload_dlls=lambda: None))
        paths = list(rt._preload_paths(windows))
        if windows:
            root = ("cu13", "bin", "x86_64") if major == "13" else ("cublas", "bin")
            assert paths[0] == ("nvidia", *root, f"cublasLt64_{major}.dll")
            assert ("nvidia", "cudnn", "bin", "cudnn64_9.dll") in paths
        else:
            assert paths[0] == ("nvidia", "cu13" if major == "13" else "cublas",
                                "lib", f"libcublasLt.so.{major}")
            assert paths[-1] == ("nvidia", "cudnn", "lib", "libcudnn.so.9")
