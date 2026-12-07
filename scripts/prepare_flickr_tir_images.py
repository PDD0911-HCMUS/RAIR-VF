"""Prepare ImageScope's pinned Flickr 1K image release, explicitly on Ginger."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Experiments.benchmark_protocol import PROTOCOL_PATH, canonical_hash, load_track
from scripts.prepare_comparison_data import read_pinned_source, write_immutable


def file_hash(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def obtain_archive(spec: dict, path: Path, download: bool) -> Path:
    if path.is_file():
        if path.stat().st_size != spec["archive_bytes"] or file_hash(path) != spec["archive_sha256"]:
            raise ValueError("Existing Flickr archive differs from the pinned official release; not overwritten")
        return path
    if not download:
        raise FileNotFoundError("Pinned image archive missing; --download is required for network transfer")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        request = urllib.request.Request(spec["archive_url"], headers={"User-Agent": "RAIR-corpus-preparation/1"})
        with tempfile.NamedTemporaryFile(prefix=path.name + "-", suffix=".part", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            with urllib.request.urlopen(request, timeout=120) as response:
                if not response.geturl().startswith("https://"):
                    raise ValueError("Refusing an insecure archive redirect")
                shutil.copyfileobj(response, stream, length=1024 * 1024)
        if temporary.stat().st_size != spec["archive_bytes"] or file_hash(temporary) != spec["archive_sha256"]:
            raise ValueError("Downloaded Flickr archive failed the official LFS SHA-256 lock")
        if path.exists():
            raise FileExistsError("Another archive appeared; preserve it and rerun verification")
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return path


def extract_gallery(archive_path: Path, native_root: Path, paths: list[str], csv_content: bytes) -> dict:
    from PIL import Image

    wanted = set(paths)
    if len(wanted) != len(paths) or any(Path(path).name != path for path in paths):
        raise ValueError("Gallery must have unique plain image filenames")
    csv_path = native_root / "test_1k_flickr.csv"
    if csv_path.exists() and csv_path.read_bytes() != csv_content:
        raise ValueError("Existing native CSV differs from the frozen source; no images extracted")
    image_dir = native_root / "images"
    if image_dir.exists() and {p.name for p in image_dir.iterdir()} - wanted:
        raise ValueError("Native image directory contains entries outside the frozen 1K corpus")
    inventory = []
    with zipfile.ZipFile(archive_path) as archive:
        members = {}
        for info in archive.infolist():
            if info.is_dir():
                continue
            member = PurePosixPath(info.filename.replace("\\", "/"))
            if member.name not in wanted:
                continue
            if member.is_absolute() or ".." in member.parts or ":" in info.filename:
                raise ValueError("Unsafe image archive member")
            if member.name in members or info.file_size > 32 * 1024 * 1024:
                raise ValueError("Duplicate or unexpectedly large image archive member")
            members[member.name] = info
        if set(members) != wanted:
            raise ValueError("Official archive does not cover the complete frozen 1K gallery")
        for path in paths:
            content = archive.read(members[path])
            with Image.open(io.BytesIO(content)) as picture:
                if picture.format != "JPEG":
                    raise ValueError("Archive gallery entries must be JPEG images")
                picture.load()
            write_immutable(image_dir / path, content)
            inventory.append({"image_path": path, "sha256": hashlib.sha256(content).hexdigest()})
    if {p.name for p in image_dir.iterdir()} != wanted:
        raise ValueError("Native directory membership differs from the benchmark gallery")
    write_immutable(native_root / "test_1k_flickr.csv", csv_content)
    return {"images": len(inventory), "inventory_sha256": canonical_hash(inventory), "native_gallery_order": "sorted_filenames"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path, help="Native Flickr30K root; images/ is created below it.")
    parser.add_argument("--archive", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true")
    mode.add_argument("--extract-existing", action="store_true")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "results" / "protocol_v2" / "flickr_1k_release_preparation.json")
    args = parser.parse_args()
    if args.download and os.name == "nt":
        parser.error("Run large image downloads on Ginger as selected for this project")
    benchmark = load_track("flickr_TIR_optional_control")
    config = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    spec = config["comparison_design"]["image_sources"]["flickr_imagescope_1k"]
    archive_path = args.archive or args.dataset_root.parent / "images_flickr_1k_test.zip"
    report = {"mode": "plan_only", "expected_images": len(benchmark["gallery_paths"]),
              "archive_url": spec["archive_url"], "archive_sha256": spec["archive_sha256"],
              "archive_bytes": spec["archive_bytes"], "dataset_root": str(args.dataset_root),
              "imagescope_linked_archive_byte_identity_verified": False, "evaluation_ready": False}
    if args.download or args.extract_existing:
        obtain_archive(spec, archive_path, args.download)
        csv_cache = PROJECT_ROOT / "datasets" / "Flickr" / "protocol_v2" / "upstream" / "imagescope_test_1k_flickr.csv"
        csv_content = read_pinned_source(spec["csv_url"], csv_cache, spec["csv_sha256"], args.download)
        report.update(extract_gallery(archive_path, args.dataset_root, benchmark["gallery_paths"], csv_content))
        report.update(mode="prepared", imagescope_linked_archive_byte_identity_verified=True,
                      dataset_revision=spec["revision"])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
