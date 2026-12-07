"""Frozen benchmark inputs and exact ranking, without database or model imports."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = PROJECT_ROOT / "Experiments" / "protocol_v2.json"


def canonical_hash(value: Any) -> str:
    content = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def relative_image_path(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Image paths must be nonempty strings")
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or ":" in value or not path.suffix:
        raise ValueError(f"Expected a relative image filename: {value}")
    return path.as_posix()


def image_key(value: Any, dataset: str) -> str:
    """Recognize COCO filename aliases, not arbitrary strings containing digits."""
    path = PurePosixPath(str(value).replace("\\", "/"))
    stem = path.stem
    if dataset == "visdial":
        match = re.fullmatch(r"(?:(?:COCO_(?:train|val)2014|VisualDialog_val2018)_)?(\d+)", stem)
        if match:
            return str(int(match.group(1)))
    elif dataset == "flickr30k" and stem.isdecimal():
        return str(int(stem))
    return path.as_posix()


def load_manifest(path: Path, dataset: str, kind: str, expected_count: int, expected_hash: str) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a manifest object: {path}")
    if (payload.get("protocol_version"), payload.get("dataset"), payload.get("kind")) != ("v2", dataset, kind):
        raise ValueError(f"Wrong manifest version, dataset, or kind: {path}")
    records = payload.get("records")
    if not isinstance(records, list) or len(records) != expected_count or payload.get("count") != expected_count:
        raise ValueError(f"Expected {expected_count} {kind} records in {path}")
    digest = canonical_hash(records)
    if digest != expected_hash or digest != payload.get("records_sha256"):
        raise ValueError(f"Frozen manifest hash mismatch: {path}")
    return payload


def load_track(track_id: str, protocol_path: Path = PROTOCOL_PATH, project_root: Path = PROJECT_ROOT) -> dict:
    config = json.loads(protocol_path.read_text(encoding="utf-8"))
    tracks = {track["id"]: track for track in config["tracks"]}
    if track_id not in tracks:
        raise ValueError(f"Unknown benchmark track: {track_id}; choose from {', '.join(tracks)}")
    track = tracks[track_id]
    dataset = track["dataset"]
    gallery_path = project_root / track["gallery_manifest"]
    query_path = project_root / track["query_manifest"]
    gallery = load_manifest(gallery_path, dataset, "gallery", track["expected_gallery_images"], track["gallery_records_sha256"])
    queries = load_manifest(query_path, dataset, "queries", track["expected_query_episodes"], track["query_records_sha256"])
    paths = [relative_image_path(value) for value in gallery["records"]]
    keys = [image_key(path, dataset) for path in paths]
    if len(set(paths)) != len(paths) or len(set(keys)) != len(keys):
        raise ValueError("Gallery contains duplicate paths or duplicate image identities")
    gallery_paths = set(paths)
    query_ids = set()
    target_ids = set()
    samples = []
    for record in queries["records"]:
        if not isinstance(record, dict):
            raise ValueError("Every query record must be an object")
        query_id = record.get("query_id")
        if not isinstance(query_id, str) or not query_id.strip() or query_id in query_ids:
            raise ValueError(f"Missing or duplicate query_id: {query_id}")
        path = relative_image_path(record.get("image_path"))
        if path not in gallery_paths:
            raise ValueError(f"Target is absent from the specified gallery: {path}")
        key = image_key(path, dataset)
        if str(record.get("image_id")) != key:
            raise ValueError(f"Target image_id does not match image_path: {query_id}")
        caption = record.get("initial_caption")
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"Missing official initial caption: {query_id}")
        query_ids.add(query_id)
        target_ids.add(key)
        samples.append({
            "query_id": query_id,
            "image_id": key,
            "image_path": path,
            "base_caption": caption,
            "caption_index": record.get("caption_index"),
            "dialog_index": record.get("source_index"),
            "split": "benchmark_manifest",
        })
    if len(target_ids) != track["expected_distinct_target_images"]:
        raise ValueError("Unexpected distinct target count")
    return {
        "track": track,
        "samples": samples,
        "gallery_paths": paths,
        "provenance": {
            "protocol_id": config["protocol_id"],
            "track_id": track_id,
            "dataset": dataset,
            "query_manifest": str(query_path),
            "gallery_manifest": str(gallery_path),
            "query_records_sha256": queries["records_sha256"],
            "gallery_records_sha256": gallery["records_sha256"],
            "query_episodes": len(samples),
            "distinct_target_images": len(target_ids),
            "gallery_images": len(paths),
            "feedback_protocol": ("adaptive_local_vlm_not_released_dialogue_replay"
                                  if track["max_refinement_turns"] else "none_single_shot_TIR"),
            "full_method_protocol_equivalence_claimed": False,
            "full_v2_readiness_certified": False,
        },
    }


def image_coverage(paths: list[str], image_root: Path) -> dict:
    image_root = image_root.expanduser().resolve()
    missing = [path for path in paths if not (image_root / relative_image_path(path)).is_file()]
    return {
        "image_root": str(image_root),
        "expected_images": len(paths),
        "present_images": len(paths) - len(missing),
        "missing_images": len(missing),
        "missing_examples": missing[:20],
        "complete": not missing,
    }


def select_gallery_positions(available_paths: list[str], expected_paths: list[str], dataset: str) -> list[int]:
    positions = {}
    expected_keys = [image_key(path, dataset) for path in expected_paths]
    if len(set(expected_keys)) != len(expected_keys):
        raise ValueError("Duplicate image identities in requested gallery")
    wanted = set(expected_keys)
    for index, path in enumerate(available_paths):
        key = image_key(path, dataset)
        if key not in wanted:
            continue
        if key in positions:
            raise ValueError(f"Ambiguous duplicate embedding rows for image {key}; freeze one row per image")
        positions[key] = index
    missing = [path for path, key in zip(expected_paths, expected_keys) if key not in positions]
    if missing:
        raise ValueError(f"Gallery embeddings missing for {len(missing)} images; examples: {missing[:10]}")
    return [positions[key] for key in expected_keys]


def restrict_gallery(gallery: dict, benchmark: dict) -> dict:
    import numpy as np

    paths = benchmark["gallery_paths"]
    dataset = benchmark["track"]["dataset"]
    positions = select_gallery_positions(gallery["image_id"], paths, dataset)
    result = {
        "image_id": [gallery["image_id"][index] for index in positions],
        "caption": [gallery["caption"][index] for index in positions],
        "benchmark_target_positions": {image_key(path, dataset): i for i, path in enumerate(paths)},
        "benchmark_dataset": dataset,
    }
    for field in ("img_em", "cap_em"):
        matrix = np.asarray(gallery[field], dtype=np.float32)[positions]
        if matrix.ndim != 2 or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid {field} matrix")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError(f"Zero-norm {field} embeddings")
        result[field] = np.ascontiguousarray(matrix / norms)
    if result["img_em"].shape != result["cap_em"].shape:
        raise ValueError("Image and caption embeddings have different shapes")
    if any(not isinstance(caption, str) or not caption.strip() for caption in result["caption"]):
        raise ValueError("Every benchmark gallery image must have a description")
    return result


def exact_search(query_embedding: Any, gallery: dict, sample: dict, top_k: int, strategy: str, alpha: float) -> tuple:
    import numpy as np

    if top_k < 1:
        raise ValueError("top_k must be positive")
    query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
    if not np.isfinite(query).all() or np.linalg.norm(query) == 0:
        raise ValueError("Invalid query embedding")
    query = query / np.linalg.norm(query)
    if strategy == "image":
        scores = gallery["img_em"] @ query
    elif strategy == "caption":
        scores = gallery["cap_em"] @ query
    elif strategy == "fusion":
        if not 0 <= alpha <= 1:
            raise ValueError("Fusion alpha must be in [0, 1]")
        scores = alpha * (gallery["img_em"] @ query) + (1 - alpha) * (gallery["cap_em"] @ query)
    else:
        raise ValueError(f"Unknown retrieval strategy: {strategy}")
    # Manifest order is the fixed tie-breaker, independent of DB row order.
    order = np.argsort(-scores, kind="stable")
    target = gallery["benchmark_target_positions"][image_key(sample["image_path"], gallery["benchmark_dataset"])]
    rank = int(np.flatnonzero(order == target)[0]) + 1
    selected = order[:top_k]
    return (
        [gallery["image_id"][i] for i in selected],
        [gallery["caption"][i] for i in selected],
        [float(scores[i]) for i in selected],
        rank,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Check frozen benchmark manifests and gallery image coverage; no DB or models.")
    parser.add_argument("--track", required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    benchmark = load_track(args.track)
    report = {"benchmark": benchmark["provenance"], "images": image_coverage(benchmark["gallery_paths"], args.image_root),
              "database_checked": False, "models_loaded": False}
    content = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content + "\n", encoding="utf-8")
    print(content)
    if not report["images"]["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
