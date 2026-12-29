"""Run from a directory outside the checkout with an installed wheel and python -I."""

import importlib.metadata as md
from pathlib import Path
import sysconfig
import sys

import occular
from occular import _decoder_backend as backend

dist = md.distribution("occular-ocr")
files = [str(p).replace("\\", "/") for p in dist.files]
assert not any(
    "weights/" in p or p.endswith((".onnx", ".whl", ".npz", ".pkl")) for p in files
)
assert not any(r.startswith("occular-decode") for r in dist.requires)
assert dist.version == occular.__version__
assert (
    Path(occular.__file__)
    .resolve()
    .parent.parent == Path(sysconfig.get_path("platlib")).resolve()
)
assert "occular/cyr_decode_config.json" in files
assert not any(f.lower().endswith((".dll", ".pth")) for f in files)
if sys.platform == "win32":
    assert any(r.startswith("msvc-runtime") for r in dist.requires)
if sys.argv[1] == "rust":
    module = backend.native_module("rust")
    assert module.__name__ == "occular.occular_decode"
    assert module.__version__ == "0.2.2" and module.dictionary_filter is True
    assert backend.native_module("auto") is module
    assert any(f.endswith("/licenses/RUST-DEPENDENCIES.txt") for f in files)
else:
    assert backend.native_module("auto") is None
print(dist.version, occular.__file__, sys.argv[1])
