from types import SimpleNamespace as Obj
import sys
import zipfile
import zipimport

import pytest

from occular import cli, parallel


@pytest.mark.parametrize("cuda,requested,can_spawn,expected", [
    ("detector", None, True, 1),
    ("recognizer", None, True, 1),
    ("none", None, True, 3),
    ("detector", 2, True, 2),
    ("none", 2, False, 1),
])
def test_folder_uses_loaded_sessions(tmp_path, monkeypatch, cuda, requested, can_spawn, expected):
    for i in range(3):
        (tmp_path / f"{i}.png").touch()

    def model(name):
        provider = "CUDAExecutionProvider" if cuda == name else "CPUExecutionProvider"
        return Obj(session=Obj(get_providers=lambda: [provider]))

    base = Obj(gpu=True, num_threads=2, detector=model("detector"), recognizer=model("recognizer"))
    p = Obj(_pipeline=base, process_image=lambda path: [])
    monkeypatch.setattr(parallel, "auto_workers", lambda n: n)
    monkeypatch.setattr(parallel, "can_use_processes", lambda pipe: can_spawn)
    monkeypatch.setattr(parallel, "processes_safe", lambda: True)
    used = []

    def run(pipe, tasks, workers, threads, on_done):
        used.append(workers)
        for i in range(len(tasks)):
            on_done(i, ([], None))

    monkeypatch.setattr(parallel, "run_tasks", run)
    cli._run_batch(p, tmp_path, Obj(output=None, workers=requested))
    assert (used or [1]) == [expected]


@pytest.mark.parametrize("guarded", [True, False])
def test_zip_launcher_guard(tmp_path, monkeypatch, guarded):
    path = tmp_path / "ocr.exe"
    code = "if __name__ == '__main__':\n    run()" if guarded else "run()"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("__main__.py", code)
    main = Obj(__file__=str(path / "__main__.py"), __loader__=zipimport.zipimporter(str(path)))
    monkeypatch.setitem(sys.modules, "__main__", main)
    monkeypatch.setattr(parallel, "_warned", True)
    seen = []
    main.__name__ = "__main__"
    main.run = lambda: seen.append(parallel.processes_safe())
    exec(compile(code, main.__file__, "exec"), vars(main))
    assert seen == [guarded]
