import ctypes
import importlib.util

import pytest

from occular import _runtime as rt


@pytest.mark.parametrize("error", [MemoryError, OSError])
def test_preload_no_stdout(monkeypatch, capsys, error):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(rt.ort, "_get_nvidia_dll_paths",
                        lambda *a, **kw: [("nvidia", "lib", "libcublas.so.13")], raising=False)
    calls = []

    def load(name, **kwargs):
        calls.append(str(name))
        raise error("simulated")

    monkeypatch.setattr(ctypes, "CDLL", load)
    if error is MemoryError:
        with pytest.raises(MemoryError):
            rt._preload()
    else:
        rt._preload()
    assert calls
    assert not capsys.readouterr().out
