import subprocess
import sys

import pytest


@pytest.mark.parametrize("code,allowed", [
    ('# if __name__ == "__main__":\nrun()', False),
    ("""s = 'if __name__ == "__main__":'\nrun()""", False),
    ('if __name__ == "__main__":\n    pass\nrun()', False),
    ('if __name__ == "__main__":\n    run()', True),
])
def test_active_guard(tmp_path, code, allowed):
    script = tmp_path / "app.py"
    script.write_text("from occular.parallel import processes_safe\n"
                      "def run(): print(processes_safe())\n" + code)
    result = subprocess.run([sys.executable, str(script)], capture_output=True,
                            text=True, check=True, timeout=10)
    assert result.stdout.strip() == str(allowed)


def test_unguarded_thread_with_unrelated_guard(tmp_path):
    script = tmp_path / "thread_app.py"
    script.write_text("""from concurrent.futures import ThreadPoolExecutor
from occular.parallel import processes_safe
with ThreadPoolExecutor(1) as pool:
    print(pool.submit(processes_safe).result(timeout=4))
if __name__ == "__main__":
    pass
""")
    result = subprocess.run([sys.executable, str(script)], capture_output=True,
                            text=True, check=True, timeout=10)
    assert result.stdout.strip() == "False"
