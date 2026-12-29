"""No downloads. Run against a checkout AND the final wheel outside that checkout."""

from concurrent.futures import ThreadPoolExecutor
import gc
import inspect
import os
from types import SimpleNamespace
import weakref
import numpy as np
import pytest

from occular import ocr, ocr_detailed, OCRPipeline, Settings, _runtime
from occular import _decoder_backend as back
from occular.decoder_lm import LMDecoder
from occular.multilingual import MultilingualRouter


@pytest.fixture
def lm(tmp_path):
    model, words = tmp_path / "lm.npz", tmp_path / "words.txt"
    columns = {
        f"{key}{n}": np.array([0], dtype="uint64" if key == "k" else "float32")
        for key in ("k", "lp", "bo")
        for n in range(1, 5)
    }
    np.savez(model, **columns)
    words.write_text("AA\nA\nВ\n", encoding="utf8")
    return model, words


def absent(name):
    raise ModuleNotFoundError(name, name=name)


def test_compatibility_and_absence(monkeypatch, lm):
    for fn in [ocr, ocr_detailed, OCRPipeline, Settings]:
        assert inspect.signature(fn).parameters["decoder"].default == "auto"
    monkeypatch.setattr(back, "import_module", absent)
    assert LMDecoder("A", lm_files=lm).backend == "python"
    with pytest.raises(back.DecoderUnavailableError, match="No Rust"):
        OCRPipeline(decoder="rust")
    with pytest.raises(ValueError, match="decoder"):
        OCRPipeline(decoder="gpu")
    assert back.validate_decoder("rust", lm=False) == "rust"
    assert (
        back.decoder_info(SimpleNamespace(decoder_mode="auto", lm=False))["active"]
        == "greedy"
    )


def test_forced_python_and_env(monkeypatch, lm):
    monkeypatch.setattr(back, "import_module", lambda name: pytest.fail(name))
    assert LMDecoder("A", lm_files=lm, decoder="python").native is None
    monkeypatch.setenv("OCCULAR_NATIVE_DECODER", "0")
    assert LMDecoder("A", lm_files=lm).native is None


@pytest.mark.parametrize("problem", [OSError("DLL"), ImportError("ABI"), None])
def test_incompatible(monkeypatch, problem):
    def load(name):
        if problem:
            raise problem
        return SimpleNamespace(__version__="9.0")

    monkeypatch.setattr(back, "import_module", load)
    with pytest.warns(RuntimeWarning, match="ABI"):
        assert back.native_module("auto") is None
    with pytest.raises(back.DecoderUnavailableError):
        back.native_module("rust")


def test_failure_is_not_fallback(monkeypatch, lm):
    class Broken:
        @staticmethod
        def from_npz(*a, **kw):
            raise RuntimeError("weights")

        decode = decode_batch_greedy = vocab_size = from_npz

    monkeypatch.setattr(
        back,
        "import_module",
        lambda name: SimpleNamespace(__version__=back.NATIVE_VERSION, dictionary_filter=True, Decoder=Broken),
    )
    with pytest.raises(back.DecoderLoadError, match="weights"):
        LMDecoder("A", lm_files=lm)
    model = LMDecoder("A", lm_files=lm, decoder="python")
    model.native = SimpleNamespace(
        decode=Broken.from_npz, decode_batch_greedy=Broken.from_npz
    )
    x = np.zeros((1, 1, 2))
    for fn, arg in [(model.decode, x), (model.decode_many, [x])]:
        with pytest.raises(back.DecoderInferenceError) as err:
            fn(arg)
        assert isinstance(err.value.__cause__, RuntimeError)
        with pytest.raises(back.DecoderInferenceError):
            _runtime.check_inference_error(err.value)


@pytest.mark.parametrize("kind", ["python", "rust"])
def test_batch_empty_invalid_concurrent(kind, lm):
    if kind == "rust" and back.native_module("auto") is None:
        pytest.skip("no native extension")
    d = LMDecoder("AВ 1", decoder=kind, lm_files=lm, alpha=0.2, beta=0.7, beam_width=11)
    x = np.eye(5, dtype=np.float32)[[1, 1, 0, 1, 3, 2, 0, 4, 0, 4]][None] * 24
    empty = x[:, :0]
    expected = d.decode(x)
    assert expected[0] == "AA В11" and expected[1] == pytest.approx(1)
    assert d.decode_many([]) == []
    assert d.decode(empty) == ("", 0.0)
    assert d.decode_many([empty, np.asfortranarray(x), x]) == [
        ("", 0.0),
        expected,
        expected,
    ]
    for bad in [x[0], x[:, :, :3], x * np.nan, np.repeat(x, 2, 0)]:
        with pytest.raises(ValueError):
            d.decode_many([bad])
    with ThreadPoolExecutor(4) as pool:
        assert (
            list(pool.map(d.decode_many, [[x, x]] * 64)) == [[expected, expected]] * 64
        )
    ref = weakref.ref(d)
    del d
    gc.collect()
    assert ref() is None


def test_compressed_and_custom(lm):
    if back.native_module("auto") is None:
        pytest.skip("no native extension")
    with np.load(lm[0]) as z:
        data = dict(z)
    np.savez_compressed(lm[0], **data)
    with pytest.warns(UserWarning, match="numpy"):
        rs = LMDecoder("🚀Q ї", lm_files=lm, decoder="rust", lock_codes=False)
    py = LMDecoder("🚀Q ї", lm_files=lm, decoder="python", lock_codes=False)
    x = np.eye(5)[[1, 0, 2, 3, 4]][None] * 12
    a, b = rs.decode(x), py.decode(x)
    assert a[0] == b[0] == "🚀Q ї"
    assert abs(a[1] - b[1]) < 1e-6


def test_router_policy():
    router = MultilingualRouter(decoder="python")
    assert router.decoder_mode == "python"
    assert router._cyr_lm("be") is None
    assert back.decoder_info(SimpleNamespace(_router=router))["languages"] == {
        "be": "greedy"
    }


def test_restricted_unigram_dictionary(lm):
    """An excluded word may still be a prefix of a valid word."""
    from occular._pylm import _h64

    if os.getenv("OCCULAR_TEST_NATIVE") == "1":
        assert back.native_module("rust") is back.native_module("auto")
    elif back.native_module("auto") is None:
        pytest.skip("no compatible native extension in fallback run")
    model, words = lm
    words.write_text("AB\nB\n", encoding="utf8")
    keys = sorted([_h64(("A",)), _h64(("B",))])
    columns = {
        f"{key}{n}": np.array(
            keys if key == "k" else [0.0, 0.0],
            dtype="uint64" if key == "k" else "float32",
        )
        for key in ("k", "lp", "bo")
        for n in range(1, 5)
    }
    np.savez(model, **columns)
    x = np.array([[[-20, 2, 1]]], dtype=np.float32)
    for impl in ("python", "rust"):
        d = LMDecoder("AB", decoder=impl, lm_files=lm)
        assert d.decode(x)[0] == "B"


@pytest.mark.parametrize("fault", ["version", "flag", "class", "decode", "decode_batch_greedy",
                                  "vocab_size", "from_npz", "dependency"])
def test_native_capabilities(monkeypatch, fault):
    methods = {m: lambda: None for m in ("from_npz", "decode", "decode_batch_greedy", "vocab_size")}
    methods.pop(fault, None)
    calls = []

    def load(name):
        calls.append(name)
        if fault == "dependency":
            raise ModuleNotFoundError("missing dependency", name="other")
        return SimpleNamespace(
            __version__="0.2.0" if fault == "version" else back.NATIVE_VERSION,
            dictionary_filter=fault != "flag",
            Decoder=None if fault == "class" else type("Decoder", (), methods),
        )

    monkeypatch.setattr(back, "import_module", load)
    with pytest.warns(RuntimeWarning):
        assert back.native_module("auto") is None
    with pytest.raises(back.DecoderUnavailableError) as err:
        back.native_module("rust")
    assert isinstance(err.value.__cause__, ImportError)
    assert calls == ["occular.occular_decode"] * 2


def test_native_subprocess():
    import subprocess
    import sys
    import json
    from pathlib import Path

    if back.native_module("auto") is None and os.getenv("OCCULAR_TEST_NATIVE") != "1":
        pytest.skip("no native extension")
    probe = Path(__file__).with_name("native_guard.py")
    env = dict(os.environ, PYTHONPATH=str(Path(back.__file__).resolve().parents[1]))
    output = subprocess.check_output([sys.executable, str(probe)], text=True, timeout=60, env=env)
    data = json.loads(output)
    assert data.pop("fortran") is True
    assert data.pop("empty") == data.pop("batch_empty") == "accepted"
    assert len(data) >= 20
    assert set(data.values()) == {"ValueError"}


@pytest.mark.parametrize("damage", ["stored", "deflated", "truncated"])
def test_lm_integrity_and_retry(lm, damage):
    import zipfile

    model, words = lm
    if damage == "deflated":
        with zipfile.ZipFile(model) as z:
            members = [(n, z.read(n)) for n in z.namelist()]
        with zipfile.ZipFile(model, "w", zipfile.ZIP_DEFLATED, compresslevel=0) as z:
            for name, data in members:
                z.writestr(name, data)
    original = model.read_bytes()
    buf = bytearray(original)
    if damage == "truncated":
        del buf[-10:]
    else:
        with zipfile.ZipFile(model) as z:
            start = z.getinfo("lp1.npy").header_offset
            data = z.read("lp1.npy")
        buf[buf.index(data, start) + len(data) - 1] ^= 1
    model.write_bytes(buf)
    native = back.native_module("auto")
    if native:
        with pytest.raises(ValueError):
            native.Decoder.from_npz(["", "A"], str(model), str(words))
    for mode in (["auto", "python", "rust"] if native else ["auto", "python"]):
        with pytest.raises(back.DecoderLoadError):
            LMDecoder("A", lm_files=lm, decoder=mode)
    model.write_bytes(original)
    assert LMDecoder("A", lm_files=lm).backend == ("rust" if native else "python")


def test_reject_unchecked_mmap(monkeypatch):
    class Old:
        def from_npz(self):
            pass
        decode = vocab_size = decode_batch_greedy = from_npz
    monkeypatch.setattr(back, "import_module", lambda name: SimpleNamespace(
        __version__="0.2.1", dictionary_filter=True, Decoder=Old))
    with pytest.warns(RuntimeWarning):
        assert back.native_module("auto") is None
    with pytest.raises(back.DecoderUnavailableError):
        back.native_module("rust")
