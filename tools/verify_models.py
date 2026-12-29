"""Offline preflight for the model directory of an Occular distribution kit.

The release lock comes from source control, not from the kit being inspected.
This tool reads bytes only. It never executes graphs or unpickles models.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent


def checked_file(root, path):
    relative = path.relative_to(root)
    current = root
    for part in relative.parts:
        current = current / part
        if part in ("", ".", "..") or current.is_symlink():
            raise ValueError(f"Unsafe kit path: {relative}")
    if not current.is_file() or root.resolve() not in current.resolve().parents:
        raise ValueError(f"Missing or external kit file: {relative}")
    return current


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def verify(root, lock, config, *, core=False):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Supply a self-contained model directory")
    if lock["schema"] != 1 or digest(config) != lock["config_sha256"]:
        raise ValueError("Unexpected lock or Cyrillic decoder configuration")
    seen = set()
    for asset in lock["files"]:
        repo, name = asset["repo"], asset["path"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+", repo):
            raise ValueError("Invalid repository")
        if not re.fullmatch(r"[0-9a-f]{40}", lock["revisions"][repo]):
            raise ValueError(f"Unpinned revision for {repo}")
        if core and not asset["core"]:
            continue
        if not re.fullmatch(r"(?:[a-z]{2}/)?[a-zA-Z0-9_-]+[.][a-z0-9]+", name):
            raise ValueError("Invalid asset name")
        if repo.endswith(("/occular-lm-ru", "/occular-lm-cyr")):
            path = root / name
        else:
            hub = root / "hub" / ("models--" + repo.replace("/", "--"))
            # A legacy offline pool can hold the same bytes under another
            # snapshot name. Check the exact local target, never trust its tag.
            revision = checked_file(root, hub / "refs/main").read_text().strip()
            if not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise ValueError(f"Invalid local cache reference for {repo}")
            path = hub / "snapshots" / revision / name
        path = checked_file(root, path)
        if path in seen:
            raise ValueError(f"Duplicate asset: {name}")
        if path.stat().st_size != asset["size"] or digest(path) != asset["sha256"]:
            raise ValueError(f"Invalid model bytes: {name}")
        seen.add(path)
    if not seen:
        raise ValueError("No assets selected")
    return len(seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("--core", action="store_true", help="Only the basic RU/EN assets")
    args = parser.parse_args()
    expected = json.loads((HERE / "model-set.json").read_text(encoding="utf-8"))
    count = verify(args.models, expected, HERE.parent / "occular/cyr_decode_config.json",
                   core=args.core)
    print(f"Verified {count} assets")
