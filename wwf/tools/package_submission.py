"""Build and verify a portable archive without caches or large generated runs."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
DIRECTORIES = ("source", "tests", "configs", "input", "results", "tools")
FILES = ("README.md", "DATA_SOURCES.md", "requirements.txt", "requirements-lock.txt", ".gitignore")


def build_archive(destination):
    destination = Path(destination).resolve()
    paths = []
    for name in FILES:
        path = ROOT / name
        if not path.is_file():
            raise ValueError(f"Required file is missing: {path}")
        paths.append(path)
    for name in DIRECTORIES:
        directory = ROOT / name
        if not directory.is_dir():
            raise ValueError(f"Required directory is missing: {directory}")
        paths.extend(p for p in sorted(directory.rglob("*")) if p.is_file()
                     and not p.is_symlink() and "__pycache__" not in p.parts
                     and p.name != ".DS_Store" and p.suffix not in (".pyc", ".pyo", ".zip"))
    entries = []
    payloads = []
    for path in paths:
        raw = path.read_bytes()
        relative = path.relative_to(ROOT).as_posix()
        if path.suffix in (".py", ".json", ".txt", ".md", ".csv"):
            if str(Path.home()).encode() in raw or str(ROOT.resolve()).encode() in raw:
                raise ValueError(f"Local path detected in package file: {relative}")
        entries.append(dict(file=relative, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
        payloads.append(("wwf/" + relative, raw))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, raw in payloads:
            member = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            member.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(member, raw)
        member = zipfile.ZipInfo("wwf/SHA256SUMS.json", date_time=(1980, 1, 1, 0, 0, 0))
        member.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(member, json.dumps(entries, indent=2) + "\n")
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive CRC verification failed")
        for entry in entries:
            raw = archive.read("wwf/" + entry["file"])
            if len(raw) != entry["bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError(f"Archive hash verification failed: {entry['file']}")
    return len(entries), destination.stat().st_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/wwf_submission.zip")
    args = parser.parse_args()
    count, size = build_archive(args.output)
    print(f"Archive verified: {count} files; {size:,} bytes.")


if __name__ == "__main__":
    main()
