"""Plan, download, or verify exactly the frozen VisDial 50K gallery on Ginger."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Experiments.benchmark_protocol import load_track


# The official COCO bucket, using a TLS-valid path-style S3 endpoint.
# The images.cocodataset.org HTTPS hostname currently fails certificate matching.
COCO_BASE_URL = "https://s3.amazonaws.com/images.cocodataset.org/"


def image_url(relative_path: str) -> str:
    if not re.fullmatch(r"unlabeled2017/[0-9]{12}\.jpg", relative_path):
        raise ValueError(f"Unexpected path in the COCO gallery: {relative_path}")
    return COCO_BASE_URL + relative_path


def checked_destination(root: Path, relative_path: str) -> Path:
    image_url(relative_path)
    root = root.expanduser().resolve()
    destination = (root / relative_path).resolve()
    if not destination.is_relative_to(root):
        raise ValueError(f"Image path escapes the explicitly selected root: {relative_path}")
    return destination


def inspect_jpeg(path: Path) -> dict:
    from PIL import Image

    with Image.open(path) as picture:
        if picture.format != "JPEG":
            raise ValueError(f"Expected a JPEG image: {path}")
        width, height = picture.size
        picture.load()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"bytes": path.stat().st_size, "width": width, "height": height, "sha256": digest.hexdigest()}


def prepare_image(relative_path: str, root: Path, download: bool, verify: bool, retries: int = 2) -> dict:
    destination = checked_destination(root, relative_path)
    if destination.exists():
        if not destination.is_file():
            raise ValueError(f"Image destination is not a regular file: {destination}")
        if download or verify:
            # Preserve existing files. A corrupt existing image fails explicitly, not silently replaced.
            return {"image_path": relative_path, "status": "verified_existing", **inspect_jpeg(destination)}
        return {"image_path": relative_path, "status": "exists_unverified"}
    if not download:
        return {"image_path": relative_path, "status": "missing"}

    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries + 1):
        temporary = None
        try:
            request = urllib.request.Request(image_url(relative_path), headers={"User-Agent": "RAIR-corpus-preparation/1"})
            with tempfile.NamedTemporaryFile(prefix=destination.name + "-", suffix=".part", dir=destination.parent, delete=False) as stream:
                temporary = Path(stream.name)
                with urllib.request.urlopen(request, timeout=60) as response:
                    if not response.geturl().startswith("https://"):
                        raise ValueError("Refusing a download redirected to insecure HTTP")
                    length = response.headers.get("Content-Length")
                    shutil.copyfileobj(response, stream, length=128 * 1024)
            details = inspect_jpeg(temporary)
            if length is not None and details["bytes"] != int(length):
                raise ValueError(f"Incomplete HTTP response for {relative_path}")
            if destination.exists():
                # Another downloader may have finished while this request was in progress.
                existing = inspect_jpeg(destination)
                if existing["sha256"] != details["sha256"]:
                    raise ValueError(f"Conflicting image appeared during download: {destination}")
                return {"image_path": relative_path, "status": "verified_existing", **existing}
            os.replace(temporary, destination)
            temporary = None
            return {"image_path": relative_path, "status": "downloaded_verified", **details}
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == retries:
                raise
            time.sleep(2 ** attempt)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    raise RuntimeError("Download retry loop exhausted")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", required=True, type=Path,
                        help="Directory that will contain unlabeled2017/. No guessed aliases are used.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true", help="Explicitly enable image downloads; run on Ginger, not local Windows.")
    mode.add_argument("--verify-only", action="store_true", help="Decode and hash existing images without network downloads.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, help="Optional transfer smoke test only; never reduces the expected 50K cohort.")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "results" / "protocol_v2" / "visdial_corpus_preparation.json")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16 or (args.limit is not None and args.limit < 1):
        parser.error("Use 1..16 workers and a positive transfer limit")
    if args.download and os.name == "nt":
        parser.error("This project schedules large downloads on Ginger; run the Linux command documented in docs/comparison_protocol.md")
    benchmark = load_track("visdial_interactive_primary")
    all_paths = benchmark["gallery_paths"]
    selected = all_paths if args.limit is None else all_paths[:args.limit]

    def process(path):
        try:
            return prepare_image(path, args.image_root, args.download, args.verify_only)
        except Exception as exc:
            return {"image_path": path, "status": "error", "error_type": type(exc).__name__, "error": str(exc)}

    items = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for index, item in enumerate(executor.map(process, selected), 1):
            items.append(item)
            if (args.download or args.verify_only) and index % 250 == 0:
                print(f"Checked {index}/{len(selected)} gallery images", flush=True)
    counts = {status: sum(item["status"] == status for item in items)
              for status in ("missing", "exists_unverified", "verified_existing", "downloaded_verified", "error")}
    complete = len(selected) == len(all_paths) and counts["verified_existing"] + counts["downloaded_verified"] == len(all_paths)
    report = {"gallery_records_sha256": benchmark["provenance"]["gallery_records_sha256"],
              "expected_gallery_images": len(all_paths), "checked_images": len(items), "image_root": str(args.image_root.resolve()),
              "mode": "download" if args.download else "verify_only" if args.verify_only else "plan_only",
              "counts": counts, "image_files_verified_complete": complete, "evaluation_ready": False,
              "source_base_url": COCO_BASE_URL, "tls_verification_disabled": False,
              "image_hashes_are_local_inventory_hashes_not_published_official_checksums": True, "images": items}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "images"}, indent=2))
    print("Report:", args.report)
    if (args.download or args.verify_only) and not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
