import subprocess
import sys


def test_plugin_hooks_outside_lock():
    subprocess.run([sys.executable, "-c", """
from occular.registry import Registry as R
from threading import Thread, Barrier

hooks = []
class Arg:
    def __hash__(self):
        hooks.append('hash')
        R.get_detector('warm')
        return 1
    def __eq__(self, other):
        hooks.append('eq')
        R.get_detector('warm')
        return False

ready = Barrier(2, timeout=3)
R.register_detector('warm', object)
warm = R.get_detector('warm')
out = []
def read(**kwargs):
    ready.wait()
    return R.get_detector('warm')

R.register_recognizer('custom', read)
def call():
    out.append(R.get_recognizer('custom', data=[{'k': (Arg(),)}]))

t = Thread(target=call, daemon=True)
t.start()
ready.wait()
assert R.get_detector('warm') is warm
t.join(2)
assert not t.is_alive() and out == [warm] and not hooks
"""], check=True, timeout=10)
