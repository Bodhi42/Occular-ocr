import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("check_assets", ROOT / "tools/verify_models.py")
checker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checker)


def test_distribution_lock():
    lock = json.loads((ROOT / "tools/model-set.json").read_text())
    assert len(lock["revisions"]) == 4
    assert len(lock["files"]) == 34
    assert sum(a["core"] for a in lock["files"]) == 7
    assert checker.digest(ROOT / "occular/cyr_decode_config.json") == lock["config_sha256"]
    assert len({(x["repo"], x["path"]) for x in lock["files"]}) == len(lock["files"])


@pytest.mark.parametrize("failure", ["missing", "corrupt", "revision", "duplicate", "escape", "config"])
def test_reject_bad_model_set(tmp_path, failure):
    data = tmp_path / "compact_lm.npz"
    data.write_bytes(b"test")
    cfg = tmp_path / "cfg"
    cfg.write_bytes(b"{}")
    repo = "Shivin11/occular-lm-ru"
    entry = dict(repo=repo, path=data.name, size=4, sha256=hashlib.sha256(b"test").hexdigest(), core=True)
    lock = dict(schema=1, revisions={repo: "a" * 40}, files=[entry], config_sha256=checker.digest(cfg))
    assert checker.verify(tmp_path, lock, cfg) == 1
    if failure == "missing":
        data.unlink()
    elif failure == "corrupt":
        data.write_bytes(b"test"[::-1])
    elif failure == "revision":
        lock["revisions"][repo] = "main"
    elif failure == "duplicate":
        lock["files"].append(entry)
    elif failure == "escape":
        entry["path"] = "../compact_lm.npz"
    elif failure == "config":
        cfg.write_bytes(b"[]")
    with pytest.raises(ValueError):
        checker.verify(tmp_path, lock, cfg)
