"""Windows x64 probe. Load pinned CRT files only at Occular import."""
import sys

_handles = []
_status = {}
_names = (
    "vcruntime140_1.dll",
    "msvcp140.dll",
    "msvcp140_1.dll",
    "msvcp140_atomic_wait.dll",
    "vcruntime140_threads.dll",
)
# The CPython 3.8 package does not include vcruntime140_threads.dll.
_PINS = {
    8: (
        "e0b66601cc28ecb171c3d4b7ac690c667f47da6b6183bff80604c84c00d265ab",
        "cb3c74d6fcc091f4eb7c67ee5eb5f76c1c973dea8b1c6b851fcca62c2a9d8aa8",
        "8e49a6d937ee6ac20d949629b54e28caf01aef312bc7184063280346b35899e3",
        "6816a8212a20072e5d34d56d9bdc3c8fd8ee0759343a7936d237622f30e2508a",
    ),
    9: (
        "26e470b29bed3d873e0c328186e53f95e9edbfe0b0fd0cda44743a0b1a04a828",
        "9057d39b36b6c7d054865ee2bf9cde7a490fe3b01ec4e82514687e24f576269f",
        "a65249861238e1c18b84ae5d112617c438d83a76b67eddc170ad82dbc2338665",
        "fbf41e4b53f51bbf73fee37b6120103fea6b7d5ae29916f8ef50c50cfdedeead",
        "326110c8c5cac836cfed1643304cb6bdc4a8737a7a535d6b1eff4d63878aef9d",
    ),
    10: (
        "26e470b29bed3d873e0c328186e53f95e9edbfe0b0fd0cda44743a0b1a04a828",
        "9057d39b36b6c7d054865ee2bf9cde7a490fe3b01ec4e82514687e24f576269f",
        "a65249861238e1c18b84ae5d112617c438d83a76b67eddc170ad82dbc2338665",
        "fbf41e4b53f51bbf73fee37b6120103fea6b7d5ae29916f8ef50c50cfdedeead",
        "326110c8c5cac836cfed1643304cb6bdc4a8737a7a535d6b1eff4d63878aef9d",
    ),
    11: (
        "1f2d41c4aa5db0bc33ebf7b66d72943a817d7ce6cbe880502a9403823633093f",
        "0f885b509a685d2bbfa652fed26b5fb31d88fbdab0a978c641d1c7b8aa460aa9",
        "bfad5aef4c63a669e3c140655cdfdf395b6c979b400a447bd5dcb65ed8826c3d",
        "640b2aefced484d0368eea5bdd06addd0658a3a70a49256e560d6923b404a479",
        "219915cf20822f34d5e7c1fdd4e21ae7f3396881096c51036225fb8f84b47afa",
    ),
    12: (
        "a7146c08f89fe5b04541ab507cdb59ff7b44534d4ba3c668a426c6450a03434e",
        "7c26614e1d733892c2deac7e245ce115504b1d80592dd0a01b08e3e5a55f89ca",
        "206c931bf90fdad8816de3b5e2ef80b2bcaa9406c89ecc05fe6fddffe251e982",
        "3d0cbfaa1bf3eecf5a3f4491d2960ee803cb994f30292c6adc4a07c498f60e2b",
        "40f39e8cee5f5a531b4010e18b807e8fe265b908dc58f959ecb7ebc6ea6cb11a",
    ),
    13: (
        "a7146c08f89fe5b04541ab507cdb59ff7b44534d4ba3c668a426c6450a03434e",
        "7c26614e1d733892c2deac7e245ce115504b1d80592dd0a01b08e3e5a55f89ca",
        "206c931bf90fdad8816de3b5e2ef80b2bcaa9406c89ecc05fe6fddffe251e982",
        "3d0cbfaa1bf3eecf5a3f4491d2960ee803cb994f30292c6adc4a07c498f60e2b",
        "40f39e8cee5f5a531b4010e18b807e8fe265b908dc58f959ecb7ebc6ea6cb11a",
    ),
    14: (
        "a7146c08f89fe5b04541ab507cdb59ff7b44534d4ba3c668a426c6450a03434e",
        "7c26614e1d733892c2deac7e245ce115504b1d80592dd0a01b08e3e5a55f89ca",
        "206c931bf90fdad8816de3b5e2ef80b2bcaa9406c89ecc05fe6fddffe251e982",
        "3d0cbfaa1bf3eecf5a3f4491d2960ee803cb994f30292c6adc4a07c498f60e2b",
        "40f39e8cee5f5a531b4010e18b807e8fe265b908dc58f959ecb7ebc6ea6cb11a",
    ),
}


def _scripts():
    """Resolve the Scripts entries owned by the selected distribution."""
    from importlib import metadata
    from pathlib import Path
    import os
    import sysconfig

    package = metadata.distribution("msvc-runtime")
    # The wheel uses .data/data/Scripts, NOT .data/scripts. For --user
    # pip expands this relative to the user data root, outside PythonXY.
    allowed = Path(sys.prefix).resolve() / "Scripts"
    if sys.prefix == sys.base_prefix:
        purelib = Path(sysconfig.get_path("purelib", scheme="nt_user"))
        if Path(package.locate_file("")).absolute() == purelib.absolute():
            allowed = Path(sysconfig.get_path("data", scheme="nt_user")).absolute() / "Scripts"
    files = {}
    for item in package.files or ():
        if item.name.lower() not in _names:
            continue
        path = Path(os.path.abspath(package.locate_file(item)))
        if path.parent == allowed and path.resolve() == path:
            files[item.name.lower()] = path
    return files


def _checked(files, pins, names):
    from hashlib import sha256

    result = []
    for name in names:
        path = files.get(name)
        if path is None:
            raise FileNotFoundError(name)
        with path.open("rb") as stream:
            data = stream.read(2**21)
            if stream.read(1) or sha256(data).hexdigest() != pins[name]:
                raise ValueError("unapproved runtime file: " + name)
        result.append(path)
    return result


def preload():
    if sys.platform != "win32" or _status:
        return
    import ctypes
    from importlib.util import find_spec
    from pathlib import Path

    if sys.implementation.name != "cpython" or sys.version_info.major != 3 or ctypes.sizeof(ctypes.c_void_p) != 8:
        return
    pins = dict(zip(_names, _PINS.get(sys.version_info.minor, ())))
    if not pins:
        return
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetModuleHandleW.restype = ctypes.c_void_p
    try:
        files = _scripts()
    except (ImportError, OSError, ValueError) as exc:
        _status["distribution"] = type(exc).__name__
        return
    # Do not import torch, or preload its extra dependencies on a print-only install.
    has_torch = "torch" in sys.modules or find_spec("torch") is not None
    for group, names in (("core", _names[:3]), ("torch", _names[3:])):
        if group == "torch" and not has_torch:
            break
        missing = []
        for name in names:
            if name not in pins:
                continue
            if kernel.GetModuleHandleW(name):
                _status[name] = "resident"
            elif name == _names[0] and (Path(sys.base_prefix) / name).is_file():
                _status[name] = "python"
            else:
                missing.append(name)
        try:
            for path in _checked(files, pins, missing):
                # Absolute file only. Resolve imports in the application directory
                # and System32, never add Scripts or change PATH.
                _handles.append(ctypes.WinDLL(str(path), winmode=0xA00))
                _status[path.name] = "loaded"
        except (OSError, ValueError) as exc:
            _status[group] = type(exc).__name__
            if group == "core":
                break
