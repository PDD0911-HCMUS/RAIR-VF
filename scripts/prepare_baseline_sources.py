"""Fetch only pinned baseline source archives, never weights or dependencies."""

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import sys
import tempfile
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Experiments.baseline_sources import SOURCES, verify_source


def fetch_source(name, external_root):
    target = external_root / name
    if target.exists():
        return verify_source(name, target)
    lock = SOURCES[name]
    url = f"https://codeload.github.com/{lock['repository']}/zip/{lock['commit']}"
    external_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="baseline-source-", dir=external_root) as temporary:
        temporary = Path(temporary)
        archive = temporary / "source.zip"
        with urllib.request.urlopen(url, timeout=60) as response, archive.open("wb") as writer:
            if not response.geturl().startswith("https://"):
                raise ValueError("Refusing an HTTPS downgrade")
            total = 0
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > 200 * 1024 * 1024:
                    raise ValueError("Source archive is unexpectedly large")
                writer.write(chunk)
        staging = temporary / "source"
        with zipfile.ZipFile(archive) as source:
            if sum(member.file_size for member in source.infolist()) > 300 * 1024 * 1024:
                raise ValueError("Expanded source archive is unexpectedly large")
            names = set()
            for member in source.infolist():
                path = PurePosixPath(member.filename)
                if path.is_absolute() or ".." in path.parts or ":" in member.filename or "\\" in member.filename:
                    raise ValueError("Unsafe source archive path")
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError("Source archive symlinks are not accepted")
                relative = Path(*path.parts[1:])
                if not path.parts[1:] or member.is_dir():
                    continue
                if relative in names:
                    raise ValueError("Duplicate source archive member")
                names.add(relative)
                destination = staging / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                with source.open(member) as reader, destination.open("xb") as writer:
                    shutil.copyfileobj(reader, writer)
        verify_source(name, staging)
        os.rename(staging, target)
    return verify_source(name, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "external")
    parser.add_argument("--fetch", action="store_true", help="Explicitly download small pinned source archives only.")
    args = parser.parse_args()
    report = {}
    for name in SOURCES:
        try:
            report[name] = fetch_source(name, args.root) if args.fetch else verify_source(name, args.root / name)
        except ValueError as exc:
            report[name] = {"ready": False, "reason": str(exc), **SOURCES[name]}
    print(json.dumps({"sources": report, "weights_downloaded": False, "code_executed": False}, indent=2))
    return int(any(item.get("ready") is False for item in report.values()))


if __name__ == "__main__":
    raise SystemExit(main())
