"""Checks for the Windows runtime packaging experiment. No DLL execution."""
from hashlib import sha256

import pytest

from occular import _winrt


def test_pins_per_minor():
    assert set(_winrt._PINS) == set(range(8, 15))
    for minor, values in _winrt._PINS.items():
        assert len(values) == (4 if minor == 8 else 5)
        assert all(len(bytes.fromhex(value)) == 32 for value in values)


def test_check_entire_group_before_loading(tmp_path):
    files = {k: tmp_path / k for k in ('a', 'b')}
    pins = {n: sha256(n.encode()).hexdigest() for n in files}
    files['a'].write_bytes(b'a')
    with pytest.raises(FileNotFoundError):
        _winrt._checked(files, pins, files)
    files['b'].write_bytes(b'bad')
    with pytest.raises(ValueError):
        _winrt._checked(files, pins, files)
    files['b'].write_bytes(b'b')
    assert _winrt._checked(files, pins, files) == list(files.values())


def test_user_runtime_under_data_not_python_scripts(tmp_path, monkeypatch):
    from importlib import metadata
    from pathlib import Path
    from types import SimpleNamespace
    import sysconfig

    name = 'msvcp140.dll'
    # Keep all paths in the private tree, including an unrelated Scripts
    # entry in the same RECORD. Do not trust a basename match alone.
    base = tmp_path.resolve()
    scheme = {'data': base, 'purelib': base / 'Python313' / 'site-packages',
              'scripts': base / 'Python313' / 'Scripts'}
    global_dir = base / 'standalone'
    for d in [*scheme.values(), global_dir / 'Scripts', base / 'Scripts']:
        d.mkdir(parents=True, exist_ok=True)
    dist = SimpleNamespace(files=[Path('../../Scripts') / name, Path('../Scripts') / name],
                           locate_file=lambda entry: scheme['purelib'] / entry)
    monkeypatch.setattr(metadata, 'distribution', lambda key: dist)
    monkeypatch.setattr(sysconfig, 'get_path', lambda key, scheme: paths[key])
    paths = {k: str(v) for k, v in scheme.items()}
    monkeypatch.setattr(_winrt, 'sys', SimpleNamespace(prefix=str(global_dir), base_prefix=str(global_dir)))
    assert _winrt._scripts() == {name: base / 'Scripts' / name}
    dist.files = dist.files[1:]
    assert not _winrt._scripts()
    dist.files = [Path('../../Scripts') / name]
    _winrt.sys.base_prefix = str(base / 'other')
    assert not _winrt._scripts()
