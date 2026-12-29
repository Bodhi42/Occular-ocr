from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock
import time

import pytest

from occular import _langid, model_files
from occular.multilingual import MultilingualRouter


@pytest.mark.parametrize("which", ["langid", "uk"])
def test_limited_retry_after_restoration(monkeypatch, which):
    router = MultilingualRouter()
    value = object()
    build = Mock(side_effect=[None, value])
    monkeypatch.setattr(router, "_new_langid" if which == "langid" else "_new_lm", build)
    op = router._get_langid if which == "langid" else lambda: router._cyr_lm("uk")
    assert op() is None
    assert all(op() is None for _ in range(50))
    assert build.call_count == 1
    now = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: now + 6)
    with ThreadPoolExecutor(4) as pool:
        assert all(x is value for x in pool.map(lambda _: op(), range(10)))
    assert build.call_count == 2


def test_revision_scoped(monkeypatch, tmp_path):
    import huggingface_hub
    monkeypatch.delenv("OCCULAR_CYR_LM_DIR", raising=False)
    monkeypatch.setattr(model_files, "WEIGHTS_REVISION", "detector-only")
    download = Mock(return_value="stub")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    model_files.ensure_cyr_lm("uk")
    assert download.call_count == 2
    assert all(call.kwargs.get("revision") is None for call in download.call_args_list)
    monkeypatch.setenv("OCCULAR_CYR_LM_DIR", str(tmp_path))
    (tmp_path / "uk").mkdir()
    for file in ("compact_lm.npz", "unigrams.txt"):
        (tmp_path / "uk" / file).touch()
    model_files.ensure_cyr_lm("uk")
    assert download.call_count == 2


def test_integrity_before_deserialization(monkeypatch, tmp_path):
    reader = Mock(return_value=({}, 0))
    monkeypatch.setattr(_langid.pickle, "load", reader)
    monkeypatch.setattr(_langid.pickle, "loads", reader)
    path = tmp_path / "model"
    path.write_bytes(b"placeholder")
    with pytest.raises(ValueError, match="SHA256"):
        _langid.LangID(path)
    reader.assert_not_called()
