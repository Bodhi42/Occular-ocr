"""Use the installed command's main function with deterministic page results."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from occular import cli, parallel


class Fake:
    def __init__(self):
        self._pipeline = SimpleNamespace(gpu=False, num_threads=2)

    def process_image(self, name):
        return [{"text": Path(name).name}]

    def process_pdf(self, name, **kwargs):
        return [{"page": 1, "results": self.process_image(name)}]


def invoke(tmp_path, workers, monkeypatch, **extra):
    args = SimpleNamespace(output=None, workers=workers, dpi=72, force_ocr=False)
    monkeypatch.setattr(parallel, "can_use_processes", lambda pipeline: True)
    monkeypatch.setattr(parallel, "processes_safe", lambda: True)

    def backwards(pipeline, tasks, count, threads, on_done):
        for i in reversed(range(len(tasks))):
            kind, path, *_ = tasks[i]
            lines = Fake().process_image(path)
            on_done(i, (lines, []) if kind == "image" else {"results": lines})

    monkeypatch.setattr(parallel, "run_tasks", extra.get("runner", backwards))
    cli._run_batch(extra.get("pipeline", Fake()), tmp_path, args)


@pytest.mark.parametrize("workers", [1, 2])
def test_batch_reserves_primary_and_secondary_names(tmp_path, workers, monkeypatch):
    from occular.pipeline import pymupdf
    with pymupdf().open() as doc:
        doc.new_page()
        doc.save(tmp_path / "акт.pdf")
    for name in ("Акт.jpg", "акт.png", "акт.pdf.png", "simple.jpg"):
        (tmp_path / name).touch()
    (tmp_path / "акт.txt").write_text("keep")
    (tmp_path / "акт.png.txt").write_text("reserved")
    (tmp_path / "simple.txt").write_text("old")
    invoke(tmp_path, workers, monkeypatch)
    assert {p.name: p.read_text(encoding="utf-8") for p in tmp_path.glob("*.txt")} == {
        "акт.txt": "keep", "акт.png.txt": "reserved", "simple.txt": "old", "simple.jpg.txt": "simple.jpg",
        "Акт.jpg.txt": "Акт.jpg", "акт.pdf.txt": "акт.pdf.png",
        "акт.pdf.2.txt": "акт.pdf", "акт.png.2.txt": "акт.png",
    }


@pytest.mark.parametrize("alias", ["direct", "hard", "link"])
def test_never_overwrite_input(tmp_path, alias):
    source = tmp_path / "sample.png"
    source.write_bytes(b"input")
    out = tmp_path / "output"
    if alias == "direct":
        out = source
    elif alias == "hard":
        import os
        os.link(source, out)
    else:
        try:
            out.symlink_to(source)
        except OSError:
            pytest.skip("symlinks not permitted")
    args = SimpleNamespace(out=str(out), tables=False, json=False)
    with pytest.raises(SystemExit) as ex:
        cli._run_single(Fake(), source, args)
    assert ex.value.code == 1
    assert source.read_bytes() == b"input"


def test_save_failure_does_not_publish_partial_file(tmp_path, monkeypatch):
    target = tmp_path / "report.txt"
    target.write_text("old")

    def fail(*_):
        raise PermissionError("read-only")

    monkeypatch.setattr(cli.os, "link", fail)
    with pytest.raises(PermissionError):
        cli._save(target, "new")
    assert list(tmp_path.iterdir()) == [target]
    assert target.read_text() == "old"


@pytest.mark.parametrize("workers", [1, 2])
def test_failed_write_keeps_other_results(tmp_path, monkeypatch, capsys, workers):
    for name in ("a.png", "b.png"):
        (tmp_path / name).touch()
    link = cli.os.link

    def publish(src, dst):
        if dst.name == "a.txt":
            raise PermissionError("read-only")
        link(src, dst)

    monkeypatch.setattr(cli.os, "link", publish)
    with pytest.raises(SystemExit) as ex:
        invoke(tmp_path, workers, monkeypatch)
    assert ex.value.code == 1
    assert (tmp_path / "b.txt").read_text() == "b.png"
    streams = capsys.readouterr()
    assert "a.png" in streams.err and "Done: 1/2" in streams.out


@pytest.mark.parametrize("failure", [None, "failed", "missing", "abort"])
def test_reverse_order_and_middle_page_error(tmp_path, monkeypatch, capsys, failure):
    from occular.pipeline import pymupdf
    with pymupdf().open() as doc:
        for _ in range(3):
            doc.new_page()
        doc.save(tmp_path / "book.pdf")
    (tmp_path / "book.txt").write_text("previous")
    (tmp_path / "photo.png").touch()

    def backwards(pipeline, tasks, count, threads, on_done):
        for i in reversed(range(len(tasks))):
            if i == 1 and failure:
                if failure == "missing":
                    continue
                if failure == "abort":
                    raise RuntimeError("pool failed")
                on_done(i, RuntimeError("page damaged"))
            elif i == 3:
                on_done(i, ([{"text": "ok"}], None))
            else:
                on_done(i, {"results": [{"text": str(i)}]})

    if failure:
        with pytest.raises(SystemExit) as ex:
            invoke(tmp_path, 2, monkeypatch, runner=backwards)
        assert ex.value.code == 1
        assert (tmp_path / "book.txt").read_text() == "previous"
        streams = capsys.readouterr()
        assert "book.pdf" in streams.err and "Done: 1/2" in streams.out
    else:
        invoke(tmp_path, 2, monkeypatch, runner=backwards)
        assert (tmp_path / "book.txt").read_text() == "previous"
        assert (tmp_path / "book.pdf.txt").read_text() == "0\n\n1\n\n2"
    assert (tmp_path / "photo.txt").read_text() == "ok"


def test_invalid_pdf_is_not_a_successful_batch(tmp_path, monkeypatch, capsys):
    (tmp_path / "broken.pdf").write_bytes(b"bad")
    (tmp_path / "ignored.csv").touch()
    with pytest.raises(SystemExit) as error:
        invoke(tmp_path, 1, monkeypatch)
    assert error.value.code == 1
    streams = capsys.readouterr()
    assert "Done: 0/1" in streams.out and "broken.pdf" in streams.err


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("link", ["hard", "symbolic"])
def test_batch_output_shared_with_any_input(tmp_path, monkeypatch, workers, link):
    """The old result path may actually hold the bytes of a source image."""
    import os
    data = tmp_path / "scan.txt"
    data.write_bytes(b"image bytes")
    alias = tmp_path / "second.png"
    if link == "hard":
        os.link(data, alias)
    else:
        try:
            alias.symlink_to(data.name)
        except OSError:
            pytest.skip("symlinks not permitted")
    (tmp_path / "scan.jpg").touch()
    (tmp_path / "scan.jpg.txt").write_text("keep")
    invoke(tmp_path, workers, monkeypatch)
    assert data.samefile(alias)
    assert alias.read_bytes() == b"image bytes"
    assert (tmp_path / "scan.jpg.txt").read_text() == "keep"
    assert (tmp_path / "scan.jpg.2.txt").read_text() == "scan.jpg"
    assert (tmp_path / "second.txt").read_text() == "second.png"


def test_no_clobber(tmp_path, monkeypatch):
    source = tmp_path / "акт.png"
    source.touch()
    note = tmp_path / "акт.txt"
    note.write_text("private")
    args = SimpleNamespace(out=str(note), tables=False, json=False)
    with pytest.raises(SystemExit) as failed:
        cli._run_single(Fake(), source, args)
    assert failed.value.code == 1
    invoke(tmp_path, 1, monkeypatch)
    invoke(tmp_path, 1, monkeypatch)
    assert note.read_text() == "private"
    for n in ("акт.png.txt", "акт.png.2.txt"):
        assert (tmp_path / n).read_text(encoding="utf-8") == source.name


def test_save_collision(tmp_path):
    import subprocess
    import sys
    target = tmp_path / "output"
    code = """from occular.cli import _save
from pathlib import Path
import sys
sys.stdin.read()
try:
    _save(Path(sys.argv[1]), sys.argv[2] * 100000)
except FileExistsError:
    sys.exit(17)
"""
    children = [subprocess.Popen([sys.executable, "-c", code, str(target), ch],
                                 stdin=subprocess.PIPE) for ch in "ab"]
    try:
        for proc in children:
            proc.stdin.close()
        assert sorted(proc.wait(timeout=20) for proc in children) == [0, 17]
    finally:
        for proc in children:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
    assert target.read_text() in ("a" * 100000, "b" * 100000)
    assert list(tmp_path.iterdir()) == [target]


def test_dangling(tmp_path, monkeypatch, capsys):
    broken = tmp_path / "lost.jpg"
    occupied = tmp_path / "good.txt"
    try:
        broken.symlink_to("missing")
        occupied.symlink_to("empty")
    except OSError:
        pytest.skip("symlinks not permitted")
    (tmp_path / "good.png").touch()
    with pytest.raises(SystemExit) as failed:
        invoke(tmp_path, 1, monkeypatch)
    assert failed.value.code == 1
    assert broken.name in capsys.readouterr().err
    assert occupied.is_symlink() and not (tmp_path / "empty").exists()
    assert (tmp_path / "good.png.txt").is_file()


def test_unknown_language(tmp_path, monkeypatch):
    import sys
    image = tmp_path / "photo.png"
    image.touch()
    monkeypatch.setattr(sys, "argv", ["ocr", str(image), "--languages", "xx"])
    with pytest.raises(SystemExit) as ex:
        cli.main()
    assert ex.value.code == 2


def test_help_reserves_existing_files(monkeypatch, capsys):
    import sys
    monkeypatch.setattr(sys, "argv", ["ocr", "--help"])
    with pytest.raises(SystemExit) as ex:
        cli.main()
    assert ex.value.code == 0
    help_text = capsys.readouterr().out
    assert "existing results may be replaced" not in help_text
    assert "existing files are kept" in help_text
