"""Opt-in, outside checkout, against an installed wheel and a local test image.

Set OCCULAR_COLD_IMAGE, OCCULAR_LM_DIR, HF_HUB_OFFLINE=1 and HF_HUB_CACHE.
Run this file with pytest in the test venv. Each case owns one fresh process.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Barrier

import pytest


def together(n, fn):
    barrier = Barrier(n, timeout=45)

    def invoke():
        barrier.wait()
        return fn()

    with ThreadPoolExecutor(n) as pool:
        futures = [pool.submit(invoke) for _ in range(n)]
        return [f.result() for f in futures]


def cold_start(mode, n):
    import occular
    from occular.multilingual import MultilingualRouter

    assert "site-packages" in Path(occular.__file__).parts
    expected = "python" if mode == "python" else "rust"
    router = MultilingualRouter(num_threads=1, decoder=mode)
    ids = together(n, router._get_langid)
    assert all(x is ids[0] for x in ids)
    lms = together(n, lambda: router._ru._ensure_lm())
    assert all(lm is lms[0] and lm.backend == expected for lm in lms)
    pipes = together(n, lambda: occular.OCRPipeline(num_threads=1, decoder=mode))

    def signature():
        rows = pipes[0].process_image(os.environ["OCCULAR_COLD_IMAGE"])
        if not rows or not any(row["text"].strip() for row in rows):
            raise AssertionError("Control image must have nonempty OCR")
        values = [(row["text"], row["quad"], row.get("layout_region"),
                   row.get("layout"), row.get("orientation_deg")) for row in rows]
        return hashlib.sha256(json.dumps(values, default=str).encode()).hexdigest()

    results = together(n, signature)
    assert len(set(results)) == 1
    assert pipes[0].runtime_info()["decoder"]["active"] == expected
    print("COLD_OK", results[0], flush=True)


@pytest.mark.skipif(sys.platform != "win32" or not os.getenv("OCCULAR_COLD_IMAGE"),
                    reason="Requires installed Windows wheel and local OCR assets")
@pytest.mark.parametrize("mode,n", [("auto", 2), ("rust", 2), ("python", 2), ("auto", 4)])
def test_windows_cold_start(mode, n, tmp_path):
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    child = subprocess.run(
        [sys.executable, "-I", "-B", str(Path(__file__).resolve()), mode, str(n)],
        cwd=tmp_path, env=env, capture_output=True, timeout=180,
    )
    if child.returncode:
        pytest.fail(f"cold start exited 0x{child.returncode & 0xffffffff:08X}")
    assert b"COLD_OK " in child.stdout


if __name__ == "__main__":
    cold_start(sys.argv[1], int(sys.argv[2]))


@pytest.mark.skipif(sys.platform != "win32" or not os.getenv("OCCULAR_COLD_IMAGE"),
                    reason="Opt-in physical Windows cold-start validation")
@pytest.mark.parametrize("reuse", [False, True])
def test_interpreter_after_executor_exit(reuse, tmp_path):
    # A late native WMI thread can outlive both platform.system and its caller.
    # -S excludes .pth files, including the wheel's DLL bootstrap. No OCR imports.
    script = """
import platform, time
from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(1) as p:
    assert p.submit(platform.system).result() == "Windows"
if REUSE:
    with ThreadPoolExecutor(2) as p:
        list(p.map(time.sleep, (7, 7)))
else:
    time.sleep(7)
print("PROBE_DONE")
"""
    child = subprocess.run(
        [sys.executable, "-I", "-B", "-S", "-c", script.replace("REUSE", repr(reuse))],
        cwd=tmp_path, capture_output=True, timeout=45,
    )
    if child.returncode:
        pytest.fail(f"CPython-only probe exited 0x{child.returncode & 0xffffffff:08X}")
    assert b"PROBE_DONE" in child.stdout
