"""Exercise the real parser, public configuration and constructor payload for spawn."""
import json
import sys

import pytest

from occular import cli, parallel, pipeline


@pytest.mark.parametrize("folder,flags", [
    (True, ["--json"]), (True, ["--out", "x"]), (False, ["extra"]),
    (False, ["--json", "--out", "x"]), (False, ["--image", "other"]),
    (False, ["--lang", ", "]), (False, ["--dpi", "0"]),
])
def test_invalid_combinations_before_model_loading(tmp_path, folder, flags, monkeypatch):
    source = tmp_path if folder else tmp_path / "in.png"
    if not folder:
        source.touch()
    monkeypatch.setattr(sys, "argv", ["ocr", str(source)] + flags)
    monkeypatch.setattr("occular.OCRPipeline", lambda **kw: pytest.fail("loaded model"))
    with pytest.raises(SystemExit) as ex:
        cli.main()
    assert ex.value.code == 2


@pytest.mark.parametrize("code,arch,expected", [
    ("ru", None, ["ru"]), ("en", None, ["en"]), ("ru,en", None, ["ru", "en"]),
    ("auto", "svtr_t", None), ("uk", "svtr_lcnet", ["uk"]),
])
def test_public_routing_and_worker(monkeypatch, tmp_path, code, arch, expected):
    image = tmp_path / "input.png"
    image.touch()
    argv = ["ocr", str(image), "--languages", code, "--strict-gpu", "--tables",
            "--orientation", "--unwarp", "auto", "--decoder", "python", "--no-reading-order"]
    if arch:
        argv.extend(["--model", arch])
    monkeypatch.setattr(sys, "argv", argv)
    seen = []
    monkeypatch.setattr(pipeline.OCRPipeline, "__init__", lambda self, **kw: seen.append(kw))
    monkeypatch.setattr(cli, "_run_single", lambda *_: None)
    cli.main()
    opts, = seen
    assert opts["recognizer_name"] == "multilingual"
    assert opts["recognizer_kwargs"] == dict(languages=expected, decoder="python",
                                             **({"arch": arch} if arch else {}))
    assert opts["gpu"] and opts["strict_gpu"] and opts["tables"] and opts["orientation"]
    assert opts["unwarp"] is True and opts["reading_order"] is False
    monkeypatch.setattr(parallel, "_PIPE", None)
    monkeypatch.setattr("occular._runtime.LOW_MEMORY", False)
    monkeypatch.setenv("RAYON_NUM_THREADS", "1")
    parallel._init_worker(opts, 2)
    assert seen[1] == dict(opts, num_threads=2)


def test_json_alias_and_unicode(tmp_path, monkeypatch):
    image = tmp_path / "акт 1.png"
    target = tmp_path / "итог 1.json"
    image.touch()
    monkeypatch.setattr(sys, "argv", ["ocr", str(image), "--output", str(target)])
    monkeypatch.setattr("occular.OCRPipeline", lambda **kw: type("Fake", (), {
        "process_image": lambda self, path: [{"text": "Москва"}]})())
    cli.main()
    assert json.loads(target.read_text(encoding="utf8")) == [{"text": "Москва"}]


def test_json_pdf_clean_stdout_and_render_options(tmp_path, monkeypatch, capsys):
    path = tmp_path / "мой файл.pdf"
    path.touch()
    monkeypatch.setattr(sys, "argv", ["ocr", str(path), "--dpi", "144", "--force-ocr",
                                      "--workers", "2", "--json", "--unwarp", "always"])
    pages = [{"page": 1, "method": "ocr", "results": [{"text": "Акт"}]}]

    class Pipeline:
        def __init__(self, **opts):
            assert opts["unwarp"] == "always"
            assert opts["decoder"] == "auto" and not opts["strict_gpu"]

        def process_pdf(self, name, **opts):
            assert name == str(path)
            assert opts == {"dpi": 144, "force_ocr": True, "workers": 2}
            return pages

    monkeypatch.setattr("occular.OCRPipeline", Pipeline)
    cli.main()
    assert json.loads(capsys.readouterr().out) == pages
