"""Untrusted factories may introduce dependencies, including cross-thread cycles."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("case", ["two", "three", "chain", "independent", "failure"])
def test_registry_waits(case):
    env = dict(os.environ)
    import occular

    env["PYTHONPATH"] = str(Path(occular.__file__).resolve().parents[1])
    sub = subprocess.run(
        [sys.executable, __file__, case],
        env=env,
        timeout=20,
        capture_output=True,
        text=True,
    )
    assert sub.returncode == 0, sub.stderr


def exercise(case):
    from threading import Barrier, Event, Thread
    from occular.registry import Registry as R
    from occular import _lazy

    n = 3 if case in ("three", "chain") else 2
    keys = [f"factory-{i}" for i in range(n)]
    ready = Barrier(n, timeout=4)
    release = Event()
    values, errors = {}, {}
    calls = []
    retry = {}

    def factory(i):
        def build():
            if i in retry:
                return retry[i]
            calls.append(i)
            ready.wait()
            if case == "independent":
                return i
            if case in ("chain", "failure") and i == n - 1:
                assert release.wait(4)
                if case == "failure":
                    raise ValueError("construction failed")
                return "ok"
            return R.get_recognizer(keys[(i + 1) % n])

        return build

    def call(key):
        try:
            values[key] = R.get_recognizer(key)
        except Exception as exc:
            errors[key] = exc

    for i, key in enumerate(keys):
        R.register_recognizer(key, factory(i))
    threads = [Thread(target=call, args=(key,), daemon=True) for key in keys]
    for t in threads:
        t.start()
    if case in ("chain", "failure"):
        from time import monotonic

        until = monotonic() + 4
        while monotonic() < until:
            with _lazy._lock:
                if len(_lazy._waiting) == n - 1:
                    break
            release.wait(0.001)
        else:
            raise AssertionError("dependencies did not enter wait graph")
        release.set()
    for t in threads:
        t.join(1)
    alive = [t.is_alive() for t in threads]
    print(case, alive, flush=True)
    assert not any(alive), alive
    assert sorted(calls) == list(range(n))
    assert not _lazy._pending and not _lazy._waiting
    if case in ("two", "three", "failure"):
        assert len(errors) == n and len({id(e) for e in errors.values()}) == 1
        e = next(iter(errors.values()))
        if case == "failure":
            assert isinstance(e, ValueError) and str(e) == "construction failed"
        else:
            assert isinstance(e, RuntimeError) and "cycle" in str(e).lower()
        # Retry the same key, including the very same factory identity.
        for i, key in enumerate(keys):
            retry[i] = object()
            assert R.get_recognizer(key) is retry[i]
        assert not _lazy._pending and not _lazy._waiting
    elif case == "chain":
        assert list(values.values()) == ["ok"] * n
    else:
        assert sorted(values.values()) == list(range(n))


if __name__ == "__main__":
    exercise(sys.argv[1])
