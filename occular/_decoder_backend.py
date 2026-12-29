"""Select a decoder without touching model files, the network or the Rayon pool."""
import os
import warnings
from importlib import import_module


NATIVE_VERSION = "0.2.2"
_REQUIRED = ("from_npz", "decode", "decode_batch_greedy", "vocab_size")


def _check_contract(module):
    actual = getattr(module, "__version__", None)
    if actual != NATIVE_VERSION:
        raise ImportError(f"expected occular-decode {NATIVE_VERSION}, found {actual!r}")
    if getattr(module, "dictionary_filter", None) is not True:
        raise ImportError("missing dictionary_filter capability")
    cls = getattr(module, "Decoder", None)
    if not callable(cls):
        raise ImportError("missing Decoder constructor")
    for method in _REQUIRED:
        if not callable(getattr(cls, method, None)):
            raise ImportError(f"missing Decoder.{method}")



class DecoderError(RuntimeError):
    """A decoder failure must never be mistaken for an unreadable image region."""


class DecoderUnavailableError(DecoderError):
    """The requested Rust extension is absent or incompatible."""


class DecoderLoadError(DecoderError):
    """Language model files could not be read or used."""


class DecoderInferenceError(DecoderError):
    """The loaded native backend failed during inference."""


def validate_decoder(decoder, lm=True):
    if decoder not in ("auto", "python", "rust"):
        raise ValueError("decoder must be 'auto', 'python' or 'rust'")
    if lm and decoder == "rust":
        native_module(decoder)  # Fail before downloading ONNX weights.
    return decoder


def native_module(decoder):
    if decoder == "python" or (decoder == "auto" and os.getenv("OCCULAR_NATIVE_DECODER") == "0"):
        return None
    for name in ("occular.occular_decode", "occular_decode"):
        try:
            module = import_module(name)
            _check_contract(module)
            return module
        except (ImportError, OSError) as exc:
            if isinstance(exc, ModuleNotFoundError) and exc.name == name:
                continue
            message = f"Cannot load {name} (check version, ABI and shared libraries): {exc}"
            if decoder == "rust":
                raise DecoderUnavailableError(message) from exc
            warnings.warn(message + ". Using the Python decoder.", RuntimeWarning, stacklevel=2)
            return None
    if decoder == "rust":
        raise DecoderUnavailableError(
            "decoder='rust' requires a compatible native occular-ocr wheel. "
            "No Rust extension found. Use decoder='python' or decoder='auto'."
        )
    return None


def decoder_info(rec):
    router = getattr(rec, "_router", None)
    requested = getattr(router or rec, "decoder_mode", None)
    if requested is None:
        return {"requested": None, "active": "custom"}
    ru = rec if router is None else router._ru_rec
    models = dict(getattr(router, "_cyr_lms", {}))
    loaded = getattr(ru, "_lm_decoder", None)
    if loaded is not None:
        models["ru/en"] = loaded
    active = {lang: "greedy" if model is None else model.backend for lang, model in models.items()}
    modes = set(active.values())
    enabled = rec.lm if router is None else router._use_lm
    status = "pending" if enabled else "greedy"
    if modes:
        status = next(iter(modes)) if len(modes) == 1 else "mixed"
    return {"requested": requested, "active": status, "languages": active}
