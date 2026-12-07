"""Pinned upstream executable source trees; no model imports or downloads."""

import hashlib
from pathlib import Path

from Experiments.benchmark_protocol import canonical_hash


SOURCES = {
    "ChatIR": {"repository": "levymsn/ChatIR", "commit": "c62600c90a2260c8cca44c5fb6b37bc3df53c43f",
               "source_files": 8, "source_tree_sha256_lf": "6207172b70796415c92c66fbaa5318a58dce3a037d23ec8929a62838c48d02eb"},
    "ImageScope": {"repository": "pengfei-luo/ImageScope", "commit": "7e33f1427bde225c65efb4ae0768403b387c209d",
                   "source_files": 38, "source_tree_sha256_lf": "f9198a8525d01044281e15135900c812c88a09edcccb5d5d0ca3602719f10d9b"},
    "BLIP": {"repository": "salesforce/BLIP", "commit": "056a169437371659074aa2732649d5de3bffb4a8",
             "source_files": 42, "source_tree_sha256_lf": "1d5b14c10ec5030781a1f0b405e6c423ec1979219506a227a41976cf211b258e"},
}
SOURCE_SUFFIXES = {".py", ".txt", ".json", ".yaml", ".yml"}


def source_tree(root):
    root = Path(root)
    records = []
    for path in sorted(root.rglob("*"), key=lambda value: value.relative_to(root).as_posix()):
        parts = path.relative_to(root).parts
        if any(part in {".git", "__pycache__", "image_db", "runs"} for part in parts):
            continue
        if path.is_file() and path.suffix in SOURCE_SUFFIXES:
            records.append({"path": path.relative_to(root).as_posix(),
                            "sha256_lf": hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()})
    return records


def verify_source(name, root):
    lock = SOURCES[name]
    records = source_tree(root)
    actual = canonical_hash(records)
    if len(records) != lock["source_files"] or actual != lock["source_tree_sha256_lf"]:
        raise ValueError(f"Missing or modified pinned {name} sources at {root}; do not substitute a current main branch")
    return {**lock, "root": str(Path(root).resolve()), "verified_source_tree_sha256_lf": actual,
            "line_ending_policy": "CRLF_to_LF_only", "model_checkpoint_verified": False}
