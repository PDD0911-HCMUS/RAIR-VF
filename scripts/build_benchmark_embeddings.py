"""Build versioned image, description, and fact embeddings; never alter the DB."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Experiments.benchmark_protocol import canonical_hash, image_coverage, load_track
from Experiments.comparison_protocol import audit_metadata
from scripts.generate_benchmark_metadata import load_metadata


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", default="visdial_interactive_primary")
    parser.add_argument("--image-root", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--backend", choices=["clip", "siglip"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--allow-online", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("Use a positive batch size and immutable model revision")
    benchmark = load_track(args.track)
    paths = benchmark["gallery_paths"]
    report = {"plan_only": not args.execute, "images": image_coverage(paths, args.image_root),
              "metadata_exists": args.metadata.is_file(), "backend": args.backend,
              "model": args.model, "revision": args.revision, "database_modified": False}
    print(json.dumps(report, indent=2))
    if not args.execute:
        return 0
    if os.name == "nt":
        parser.error("Run embedding generation on Ginger")
    if not report["images"]["complete"] or not args.metadata.is_file():
        parser.error("Images or uniform metadata are missing; corpus size will not be reduced")
    if args.output.exists():
        parser.error("Output already exists; do not overwrite a frozen embedding snapshot")
    records = load_metadata(args.metadata)
    image_hashes = {path: file_hash(args.image_root / path) for path in paths}
    metadata_audit = audit_metadata(records, paths, benchmark["track"]["dataset"], image_hashes=image_hashes)
    by_path = {record["image_path"]: record for record in records}
    records = [by_path[path] for path in paths]
    from PIL import Image
    import numpy as np
    from Services.RetrievalEncoderService import RetrievalEncoderService

    encoder = RetrievalEncoderService(args.backend, args.model, args.revision, args.device, not args.allow_online)
    first = encoder.embed_texts([records[0]["description"]])
    dimension = first.shape[1]
    offsets = [0]
    for record in records:
        offsets.append(offsets[-1] + len(record["visual_facts"]))
    partial = Path(str(args.output) + ".partial")
    partial.mkdir(parents=True, exist_ok=False)
    matrices = {
        "image": np.lib.format.open_memmap(partial / "image.npy", mode="w+", dtype="float32", shape=(len(paths), dimension)),
        "description": np.lib.format.open_memmap(partial / "description.npy", mode="w+", dtype="float32", shape=(len(paths), dimension)),
        "facts": np.lib.format.open_memmap(partial / "facts.npy", mode="w+", dtype="float32", shape=(offsets[-1], dimension)),
    }
    truncation_count = 0
    for start in range(0, len(paths), args.batch_size):
        batch = records[start:start + args.batch_size]
        images = []
        for record in batch:
            with Image.open(args.image_root / record["image_path"]) as image:
                images.append(image.convert("RGB"))
        end = start + len(batch)
        matrices["image"][start:end] = encoder.embed_images(images)
        for image in images:
            image.close()
        matrices["description"][start:end] = encoder.embed_texts([record["description"] for record in batch])
        truncation_count += encoder.last_generation["truncated_texts"]
        facts = [fact for record in batch for fact in record["visual_facts"]]
        for fact_start in range(0, len(facts), args.batch_size):
            fact_batch = facts[fact_start:fact_start + args.batch_size]
            target_start = offsets[start] + fact_start
            matrices["facts"][target_start:target_start + len(fact_batch)] = encoder.embed_texts(fact_batch)
            truncation_count += encoder.last_generation["truncated_texts"]
        print(f"Embeddings {end}/{len(paths)}", flush=True)
    for matrix in matrices.values():
        matrix.flush()
    matrices.clear()
    del matrix
    manifest = {"schema": "rair_frozen_embeddings_v1", "gallery_paths": paths,
                "gallery_records_sha256": benchmark["provenance"]["gallery_records_sha256"],
                "metadata_sha256": file_hash(args.metadata), "metadata_audit": metadata_audit,
                "image_inventory_sha256": canonical_hash(image_hashes),
                "backend": args.backend, "model": args.model, "revision": args.revision,
                "dtype": "float32", "normalization": "L2", "dimension": dimension,
                "fact_offsets": offsets, "text_truncation_count": truncation_count,
                "matrix_sha256": {name: file_hash(partial / f"{name}.npy") for name in ("image", "description", "facts")}}
    (partial / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    partial.rename(args.output)
    print(f"Frozen embeddings: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
