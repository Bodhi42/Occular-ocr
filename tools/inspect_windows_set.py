"""Validate the exact three sibling Windows distributions and emit portable evidence."""

import argparse, base64, csv, hashlib, io, json, re, subprocess
from datetime import datetime, timezone
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from packaging.utils import parse_wheel_filename

TAGS = {"py3-none-any", "py3-none-win_amd64", "cp38-abi3-win_amd64"}


def require(value, msg):
    if not value:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inspect(wheel, folder):
    project, version, build, tags = parse_wheel_filename(wheel.name)
    (tag,) = map(str, tags)
    require(project == "occular-ocr" and not build and tag in TAGS, wheel.name)
    windows = tag.endswith("win_amd64")
    native = tag.startswith("cp38")
    with ZipFile(wheel) as z:
        files = set(z.namelist())
        require(
            len(files) == len(z.namelist()) and z.testzip() is None,
            "Duplicate or damaged member",
        )
        dist = f"occular_ocr-{version}.dist-info/"
        index = dist + "RECORD"
        records = list(csv.reader(io.StringIO(z.read(index).decode())))
        require(
            len(files) == len(records) and files == {r[0] for r in records},
            "RECORD coverage",
        )
        for name, h, size in records:
            p = PurePosixPath(name)
            require(
                not p.is_absolute()
                and not set(p.parts) & {"..", "weights", "__pycache__"}
                and not re.search(r"[\\:]|^\.", name),
                name,
            )
            require(
                p.suffix in {".pth", ".py", ".json", ".txt", ".pyd", ".dll"}
                or name
                in {
                    dist + k
                    for k in (
                        "WHEEL",
                        "METADATA",
                        "RECORD",
                        "licenses/LICENSE",
                        "licenses/LICENSE-pyctcdecode",
                    )
                },
                name,
            )
            data = z.read(name)
            if name == index:
                require(not h and not size, index)
                continue
            expected = (
                base64.urlsafe_b64encode(hashlib.sha256(data).digest())
                .decode()
                .rstrip("=")
            )
            require(h == "sha256=" + expected and size == str(len(data)), name)
            if p.suffix == ".py":
                compile(data, name, "exec")
            if p.suffix in {".pyd", ".dll"}:
                offset = int.from_bytes(data[60:64], "little")
                require(
                    data[:2] == b"MZ"
                    and data[offset : offset + 6] == b"PE\0\0\x64\x86",
                    name,
                )
        meta = BytesParser().parsebytes(z.read(dist + "METADATA"))
        flags = BytesParser().parsebytes(z.read(dist + "WHEEL"))
        require(
            meta["Version"] == str(version) and meta["Requires-Python"] == ">=3.8",
            "metadata",
        )
        require(
            flags.get_all("Tag") == [tag]
            and flags["Root-Is-Purelib"] == str(not native).lower(),
            "tags",
        )
        deps = meta.get_all("Requires-Dist")
        require(
            not any(re.match(r"occular[-_]decode", x, re.I) for x in deps),
            "standalone decoder",
        )
        require(
            "ocr = occular.cli:main" in z.read(dist + "entry_points.txt").decode(),
            "CLI",
        )
        require(
            "occular/cyr_decode_config.json" in files
            and json.loads(z.read("occular/cyr_decode_config.json")),
            "configuration",
        )
        require(
            {dist + "licenses/LICENSE", dist + "licenses/LICENSE-pyctcdecode"} <= files,
            "licenses",
        )
        require(not any(n.lower().endswith((".dll", ".pth")) or "_vcrt" in n
                        for n in files), "runtime injection")
        require(
            ({f for f in files if f.endswith(".pyd")})
            == ({"occular/occular_decode.pyd"} if native else set()),
            "extension",
        )
        require(
            ((dist + "licenses/RUST-DEPENDENCIES.txt") in files) == native, "notices"
        )
        part = folder / tag
        part.mkdir(parents=True, exist_ok=True)
        for f in ["RECORD", "WHEEL", "entry_points.txt"]:
            (part / f).write_bytes(z.read(dist + f))
        metadata = {
            "requires": deps,
            **{k: meta[k] for k in ["Name", "Version", "License", "Requires-Python"]},
        }
        (part / "metadata.json").write_text(json.dumps(metadata, indent=2))
        return dict(
            name=wheel.name,
            sha256=sha(wheel.read_bytes()),
            bytes=wheel.stat().st_size,
            tag=tag,
            version=str(version),
            entries=len(files),
            utc=datetime.fromtimestamp(wheel.stat().st_mtime, timezone.utc).isoformat(),
            record=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wheels", type=Path)
    ap.add_argument("report", type=Path)
    ap.add_argument("--compare", type=Path, required=True)
    ap.add_argument("--revision", default="HEAD")
    ap.add_argument("--target", required=True, choices=["gnu", "msvc"])
    args = ap.parse_args()
    rev = subprocess.check_output(
        ["git", "rev-parse", args.revision], text=True
    ).strip()
    rows = [inspect(p, args.report) for p in sorted(args.wheels.glob("*.whl"))]
    require(
        len(rows) == 3
        and {x["tag"] for x in rows} == TAGS
        and len({x["version"] for x in rows}) == 1,
        "sibling set",
    )
    other = {p.name: sha(p.read_bytes()) for p in args.compare.glob("*.whl")}
    for x in rows:
        x["repeat_sha256"] = other.get(x["name"])
    report = dict(
        git=rev,
        target="x86_64-pc-windows-" + args.target,
        wheels=rows,
        cargo_lock=sha(Path("native/crate/Cargo.lock").read_bytes()),
    )
    (args.report / "manifest.json").write_text(json.dumps(report, indent=2))
    require(
        {x["name"]: x["sha256"] for x in rows} == other,
        "Different rebuild, inspect manifest",
    )


if __name__ == "__main__":
    main()
