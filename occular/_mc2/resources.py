"""Versioned, digest-pinned resources. A line-only call never needs the detector."""
import hashlib
import json
import os
from pathlib import Path

from ..model_files import WEIGHTS_HF_REPO, WEIGHTS_REVISION

BUNDLE = json.loads(Path(__file__).parent.parent.joinpath("mc2.json").read_text("utf8"))
PREFIX = "handwritten/" + BUNDLE["id"]
DETECTOR = "detector.onnx"


def local_root():
    path = os.environ.get("OCCULAR_HANDWRITTEN_DIR")
    return str(Path(path).expanduser().resolve()) if path else None


def _resolve(name, local, *, refresh=False):
    if local:
        return Path(local) / name
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import HfHubHTTPError
    try:
        kwargs = {"force_download": True} if refresh else {}
        if WEIGHTS_REVISION:
            kwargs["revision"] = WEIGHTS_REVISION
        return Path(hf_hub_download(WEIGHTS_HF_REPO, PREFIX + "/" + name, **kwargs))
    except (OSError, ValueError, RuntimeError, HfHubHTTPError) as exc:
        raise RuntimeError(
            f"MC2 resource {name} unavailable. Check your network or set "
            f"OCCULAR_HANDWRITTEN_DIR to the complete {BUNDLE['id']} directory."
        ) from exc


def _valid(path, entry):
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == entry["sha256"]


def verified_folder(local, *, detector=False):
    """Use library pins, never trust a manifest supplied by a model directory."""
    if local and (Path(local) / "model.safetensors").exists() and not (Path(local) / "encoder.onnx").exists():
        raise ValueError(f"Legacy safetensors bundle. Point OCCULAR_HANDWRITTEN_DIR at {BUNDLE['id']}.")
    root = None
    for name, entry in BUNDLE["files"].items():
        if (name == DETECTOR) != detector:
            continue
        path = _resolve(name, local)
        if not path.is_file():
            raise FileNotFoundError(f"Missing MC2 file {name}. Check OCCULAR_HANDWRITTEN_DIR.")
        if not _valid(path, entry):
            # Only the Hub can refresh its managed cache. Local weights are read-only.
            offline = os.getenv("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "YES", "TRUE"}
            if local or offline:
                raise RuntimeError(f"MC2 SHA256 mismatch for {name}. Restore {BUNDLE['id']}.")
            path = _resolve(name, None, refresh=True)
            if not _valid(path, entry):
                raise RuntimeError(f"MC2 SHA256 mismatch after downloading {name}.")
        if root is not None and path.parent != root:
            raise RuntimeError("Mixed MC2 snapshots. Use a single verified OCCULAR_HANDWRITTEN_DIR.")
        root = path.parent
    return root
