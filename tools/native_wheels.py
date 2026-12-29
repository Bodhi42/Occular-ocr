"""Build the pure fallback and the native wheel for this host. Never publish."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from packaging.utils import parse_wheel_filename
from packaging.version import Version
from wheel.wheelfile import WheelFile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "native/crate/Cargo.toml"


def notices(env):
    data = subprocess.check_output(
        [
            "cargo",
            "metadata",
            "--locked",
            "--format-version",
            "1",
            "--manifest-path",
            str(MANIFEST),
        ],
        env=env,
    )
    for package in json.loads(data)["packages"]:
        if not package["source"]:
            continue
        directory = Path(package["manifest_path"]).parent
        licenses = [
            p
            for p in sorted(directory.iterdir())
            if p.is_file() and p.name.startswith(("LICENSE", "NOTICE", "COPYING"))
        ]
        if not licenses:
            raise ValueError(f"No license for {directory.name}")
        yield f"{package['name']} {package['version']} ({package['license']})"
        for path in licenses:
            yield path.name + "\n" + path.read_text(encoding="utf-8")


def combine(base, native, out, env):
    """Keep Python metadata without bundling the CRT. Use only the tag audited by maturin."""
    package, version, _, tags = parse_wheel_filename(native.name)
    if (
        package != "occular-decode"
        or str(version) != "0.2.2"
        or any(
            (tag.interpreter, tag.abi) != ("cp38", "abi3")
            or not tag.platform.startswith(
                ("manylinux", "macosx_", "win_amd64", "musllinux")
            )
            for tag in tags
        )
    ):
        raise ValueError(f"Unexpected native tag/version: {native.name}")
    suffix = native.name.split("-", 2)[2]
    target = out / (base.name.rsplit("-", 3)[0] + "-" + suffix)
    with ZipFile(native) as src, WheelFile(base) as py:
        binaries = [
            s for s in src.namelist() if s.endswith((".so", ".pyd", ".dylib", ".dll"))
        ]
        if len(binaries) != 1 or Path(binaries[0]).name not in {
            "occular_decode.abi3.so",
            "occular_decode.pyd",
        }:
            raise ValueError(f"Unexpected extension or bundled libraries: {binaries}")
        if ("win_amd64" in suffix) != ("win_amd64" in base.name):
            raise ValueError("MSVC runtime/target mismatch")
        with WheelFile(target, "w") as dst:
            for name in py.namelist():
                if name.endswith(".dist-info/RECORD"):
                    continue  # WheelFile regenerates hashes on close.
                if name.lower().endswith((".dll", ".pth")) or "_vcrt" in name:
                    raise ValueError(f"Unexpected runtime payload: {name}")
                data = py.read(name)
                if name.endswith(".dist-info/WHEEL"):
                    lines = [
                        s
                        for s in data.decode().splitlines()
                        if s and not s.startswith(("Root-Is-Purelib:", "Tag:"))
                    ]
                    lines += ["Root-Is-Purelib: false"] + [
                        f"Tag: {t}" for t in sorted(tags)
                    ]
                    data = ("\n".join(lines) + "\n").encode()
                    info = name.rsplit("/", 1)[0]
                dst.writestr(name, data)
            dst.writestr("occular/" + Path(binaries[0]).name, src.read(binaries[0]))
            dst.writestr(
                info + "/licenses/RUST-DEPENDENCIES.txt", "\n\n".join(notices(env))
            )
    return target


def build(tmp, args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("OCCULAR_WHEEL_WIN_AMD64", None)
    env.setdefault("SOURCE_DATE_EPOCH", "1704067200")
    os.environ["SOURCE_DATE_EPOCH"] = env["SOURCE_DATE_EPOCH"]
    # Explicit encoded flags take precedence over local Cargo config and target-cpu=native.
    if any("RUSTFLAGS" in k and v for k, v in env.items()):
        raise ValueError("Remove custom Rust flags for distribution builds")
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(
        f"--remap-path-prefix={p}={s}"
        for p, s in ((ROOT, "/src"), (Path.home(), "/user"))
    )
    if sys.platform == "win32" and not args.fallback_only:
        # A GNU build is a separate experiment, never a release artifact here.
        target = "x86_64-pc-windows-msvc"
        host = subprocess.check_output(["rustc", "-vV"], env=env, text=True)
        if "host: " + target not in host.splitlines():
            raise ValueError("Windows builds require the x64 MSVC Rust toolchain")
        env["CARGO_ENCODED_RUSTFLAGS"] += "\x1f-Clink-arg=/Brepro"
    for name in ["setup.py", "README.md", "LICENSE", "LICENSE-pyctcdecode"]:
        shutil.copyfile(ROOT / name, tmp / name)
    (tmp / "occular").mkdir()
    paths = (
        subprocess.check_output(["git", "ls-files", "-z", "occular"], cwd=ROOT)
        .decode()
        .split("\0")
    )
    for name in filter(None, paths):
        if Path(name).suffix not in (".py", ".json", ".txt", ".pth"):
            raise ValueError(f"Unexpected package file: {name}")
        (tmp / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp / name)
    if args.dev:
        if not Version(args.dev).is_devrelease:
            raise ValueError("Only dev versions can override the project version")
        for name, key in [
            ("setup.py", "    version="),
            ("occular/__init__.py", "__version__ = "),
        ]:
            path = tmp / name
            # Windows text mode would rewrite every LF in the exported source.
            lines = path.read_bytes().decode("utf-8").splitlines(keepends=True)
            (i,) = [i for i, line in enumerate(lines) if line.startswith(key)]
            ending = lines[i][len(lines[i].rstrip("\r\n")):]
            lines[i] = key + repr(args.dev) + ("," if name == "setup.py" else "") + ending
            path.write_bytes("".join(lines).encode("utf-8"))

    def fallback(kind):
        folder = tmp / kind
        shutil.rmtree(tmp / "build", ignore_errors=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "build",
                "--wheel",
                "--no-isolation",
                "--outdir",
                str(folder),
            ],
            cwd=tmp,
            env=env,
            check=True,
        )
        (base,) = folder.glob("*.whl")
        shutil.copyfile(base, out / base.name)
        return base

    base = fallback("universal")
    if sys.platform == "win32":
        env["OCCULAR_WHEEL_WIN_AMD64"] = "1"
        base = fallback("windows")
    if args.fallback_only:
        return
    cmd = [
        "maturin",
        "build",
        "--release",
        "--locked",
        "--manifest-path",
        str(MANIFEST),
        "--interpreter",
        sys.executable,
        "--out",
        str(tmp / "native"),
    ]
    if sys.platform == "win32":
        cmd += ["--target", target]
    if args.zig:
        cmd.append("--zig")
    if args.compatibility:
        cmd += ["--compatibility", args.compatibility]
    subprocess.run(cmd, env=env, check=True, cwd=tmp)
    (extension,) = (tmp / "native").glob("*.whl")
    print(combine(base, extension, out, env))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dev")
    parser.add_argument("--compatibility")
    parser.add_argument("--fallback-only", action="store_true",
                        help="Build only Python wheels, without invoking the native compiler")
    parser.add_argument("--zig", action="store_true")
    with TemporaryDirectory() as temp:
        build(Path(temp), parser.parse_args())
