"""Download and validate public benchmark manifests without running models.

Preserves upstream files and records hashes. Does not download images, update
the database, or run retrieval/user simulation.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import urllib.request
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VISDIAL_DIR = PROJECT_ROOT / "datasets" / "VisDial" / "protocol_v2"
FLICKR_DIR = PROJECT_ROOT / "datasets" / "Flickr" / "protocol_v2"
SUMMARY_PATH = PROJECT_ROOT / "results" / "protocol_v2" / "manifest_audit.json"
SOURCES = {
    "chatir_gallery": (
        "https://raw.githubusercontent.com/levymsn/ChatIR/main/ChatIR_Protocol/Search_Space_val_50k.json",
        VISDIAL_DIR / "upstream" / "chatir_Search_Space_val_50k.json",
    ),
    "plugir_gallery": (
        "https://raw.githubusercontent.com/Saehyung-Lee/PlugIR/main/Protocol/Search_Space_val_50k.json",
        VISDIAL_DIR / "upstream" / "plugir_Search_Space_val_50k.json",
    ),
    "chatir_queries": (
        "https://raw.githubusercontent.com/levymsn/ChatIR/main/dialogues/VisDial_v1.0_queries_val.json",
        VISDIAL_DIR / "upstream" / "chatir_VisDial_v1.0_queries_val.json",
    ),
    "plugir_queries": (
        "https://raw.githubusercontent.com/Saehyung-Lee/PlugIR/main/dialogues/VisDial_v1.0_queries_val.json",
        VISDIAL_DIR / "upstream" / "plugir_VisDial_v1.0_queries_val.json",
    ),
    **{
        f"flickr_entities_{split}": (
            f"https://raw.githubusercontent.com/BryanPlummer/flickr30k_entities/master/{split}.txt",
            FLICKR_DIR / "upstream" / f"entities_{split}.txt",
        )
        for split in ("train", "val", "test")
    },
    "imagescope_flickr_test": (
        "https://huggingface.co/datasets/nlphuji/flickr_1k_test_image_text_retrieval/resolve/main/test_1k_flickr.csv",
        FLICKR_DIR / "upstream" / "imagescope_test_1k_flickr.csv",
    ),
}
EXPECTED_SHA256 = {
    "chatir_gallery": "8a32638192419131513f2e5a6e5159d191de6789678fb3b1faa18e1ab46b44af",
    "plugir_gallery": "8a32638192419131513f2e5a6e5159d191de6789678fb3b1faa18e1ab46b44af",
    "chatir_queries": "6db15734e21df441c932b84cf538ba660350e82dcb18e5d3ab8d0f99691cd210",
    "plugir_queries": "6db15734e21df441c932b84cf538ba660350e82dcb18e5d3ab8d0f99691cd210",
    "flickr_entities_train": "7fac836ec29afdbda7396fe5473c4156908d60d248cae75892f5a94f08016516",
    "flickr_entities_val": "764e1d2b2bae38bde75f8edda435a7ad20d404e83b77233934844f6a7dbccd9a",
    "flickr_entities_test": "58c576ebf3af64f346cc3e2ede7eb66523ab172b45c8b42414daa9f2914047e1",
    "imagescope_flickr_test": "a427bd870759196b9af09ba9cbd3f0a49c6e6a50c7eafcd9001fdd9f81219105",
}


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def canonical_hash(data: Any) -> str:
    return sha256(json.dumps(data, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode())


def fetch(source: str) -> tuple[bytes, dict[str, Any]]:
    url, destination = SOURCES[source]
    with urllib.request.urlopen(url, timeout=60) as response:
        content = response.read()
    if sha256(content) != EXPECTED_SHA256[source]:
        raise ValueError(f"Upstream artifact changed: {source}; inspect it before updating the V2 hash lock")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)
    metadata = {"url": url, "local_path": str(destination.relative_to(PROJECT_ROOT)),
                "bytes": len(content), "sha256": sha256(content)}
    print(f"Fetched {source}: {len(content):,} bytes, SHA256 {metadata['sha256']}", flush=True)
    return content, metadata


def write_manifest(path: Path, dataset: str, kind: str, records: list[Any], source_keys: list[str]) -> dict[str, Any]:
    payload = {"protocol_version": "v2", "dataset": dataset, "kind": kind,
               "count": len(records), "records_sha256": canonical_hash(records),
               "sources": source_keys, "records": records}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")
    return {key: value for key, value in payload.items() if key != "records"} | {
        "path": str(path.relative_to(PROJECT_ROOT)), "file_sha256": sha256(path.read_bytes())}


def image_id(path: str) -> str:
    stem = Path(path).stem
    return str(int(stem)) if stem.isdecimal() else stem


def parse_list(value: str) -> list[Any]:
    try:
        result = json.loads(value)
    except json.JSONDecodeError:
        result = ast.literal_eval(value)
    if not isinstance(result, list):
        raise ValueError("Expected a serialized list in Flickr CSV")
    return result


def main() -> None:
    fetched = {key: fetch(key) for key in SOURCES}
    sources = {key: result[1] for key, result in fetched.items()}
    chatir_gallery = json.loads(fetched["chatir_gallery"][0])
    plugir_gallery = json.loads(fetched["plugir_gallery"][0])
    chatir_queries = json.loads(fetched["chatir_queries"][0])
    plugir_queries = json.loads(fetched["plugir_queries"][0])
    if chatir_gallery != plugir_gallery:
        raise ValueError("ChatIR and PlugIR galleries differ; inspect IDs before proceeding")
    if len(chatir_gallery) != 50000 or len(set(chatir_gallery)) != 50000:
        raise ValueError("Expected exactly 50,000 distinct VisDial gallery paths")
    if chatir_queries != plugir_queries:
        raise ValueError("ChatIR and PlugIR query objects differ; inspect before proceeding")
    if len(chatir_queries) != 2064:
        raise ValueError("Expected 2,064 VisDial validation queries")
    gallery_paths = set(chatir_gallery)
    target_paths = [record["img"] for record in chatir_queries]
    if len(set(target_paths)) != 2064 or not set(target_paths) <= gallery_paths:
        raise ValueError("VisDial target uniqueness/gallery containment failed")
    query_records = []
    for index, record in enumerate(chatir_queries):
        caption = record["dialog"][0]
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError("Empty or invalid official VisDial initial caption")
        query_records.append({"query_id": f"visdial-val:{image_id(record['img'])}",
                              "image_id": image_id(record["img"]), "image_path": record["img"],
                              "initial_caption": caption, "source_index": index})
    manifests = [
        write_manifest(VISDIAL_DIR / "gallery_50k.json", "visdial", "gallery", chatir_gallery,
                       ["chatir_gallery", "plugir_gallery"]),
        write_manifest(VISDIAL_DIR / "queries_val_2064.json", "visdial", "queries", query_records,
                       ["chatir_queries", "plugir_queries"]),
    ]

    splits = {}
    for split in ("train", "val", "test"):
        entries = [line.strip() for line in fetched[f"flickr_entities_{split}"][0].decode("utf-8").splitlines() if line.strip()]
        if len(set(entries)) != len(entries):
            raise ValueError(f"Duplicate IDs in Flickr Entities {split}")
        splits[split] = set(entries)
    if {key: len(value) for key, value in splits.items()} != {"train": 29783, "val": 1000, "test": 1000}:
        raise ValueError("Unexpected Flickr Entities split sizes")
    if any(splits[a] & splits[b] for a, b in [("train", "val"), ("train", "test"), ("val", "test")]):
        raise ValueError("Flickr Entities splits overlap")
    all_flickr_ids = set.union(*splits.values())
    rows = list(csv.DictReader(io.StringIO(fetched["imagescope_flickr_test"][0].decode("utf-8"))))
    if len(rows) != 1000:
        raise ValueError("Expected 1,000 image rows in ImageScope Flickr CSV")
    test_paths = [row["filename"] for row in rows]
    test_ids = {image_id(path) for path in test_paths}
    if len(test_ids) != 1000 or not test_ids <= all_flickr_ids:
        raise ValueError("ImageScope test IDs are not contained in the full Flickr gallery")
    flickr_queries = []
    for row in rows:
        captions = parse_list(row["raw"])
        sentence_ids = parse_list(row["sentid"])
        if len(captions) != 5 or len(sentence_ids) != 5:
            raise ValueError("Expected five captions/sentence IDs for every Flickr test image")
        for index, caption in enumerate(captions):
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError("Empty Flickr test caption")
            flickr_queries.append({"query_id": f"flickr-test:{image_id(row['filename'])}:cap{index}",
                                   "image_id": image_id(row["filename"]), "image_path": row["filename"],
                                   "caption_index": index, "sentence_id": sentence_ids[index],
                                   "initial_caption": caption})
    if len(flickr_queries) != 5000 or len({record["query_id"] for record in flickr_queries}) != 5000:
        raise ValueError("Expected exactly 5,000 distinct Flickr caption queries")
    manifests.extend([
        write_manifest(FLICKR_DIR / "gallery_full_31783.json", "flickr30k", "gallery",
                       [value + ".jpg" for value in sorted(all_flickr_ids)],
                       [f"flickr_entities_{split}" for split in ("train", "val", "test")]),
        write_manifest(FLICKR_DIR / "gallery_imagescope_test_1000.json", "flickr30k", "gallery",
                       test_paths, ["imagescope_flickr_test"]),
        write_manifest(FLICKR_DIR / "queries_imagescope_test_5000.json", "flickr30k", "queries",
                       flickr_queries, ["imagescope_flickr_test"]),
    ])
    existing_query_file = PROJECT_ROOT / "datasets" / "VisDial" / "VisDial_v1.0_queries_val.json"
    checks = {
        "visdial_gallery_objects_identical": True,
        "visdial_gallery_bytes_identical": sources["chatir_gallery"]["sha256"] == sources["plugir_gallery"]["sha256"],
        "visdial_queries_identical": True,
        "visdial_targets_contained_in_gallery": True,
        "visdial_gallery_size": 50000, "visdial_target_images": 2064,
        "flickr_full_gallery_size": len(all_flickr_ids), "flickr_test_target_images": len(test_ids),
        "flickr_caption_queries": len(flickr_queries),
        "flickr_test_ids_overlap_with_entities_splits": {key: len(test_ids & value) for key, value in splits.items()},
        "flickr_imagescope_test_ids_equal_entities_test": test_ids == splits["test"],
        "flickr_interactive_exact_chatir_gallery_id_equivalence_verified": False,
        "image_files_and_database_coverage_checked": False,
    }
    if existing_query_file.is_file():
        checks["existing_local_visdial_queries_equal_upstream"] = json.loads(existing_query_file.read_text(encoding="utf-8")) == chatir_queries
    report = {
        "protocol_version": "v2", "sources": sources, "manifests": manifests, "checks": checks,
        "notes": [
            "The full Flickr gallery is defined explicitly by the union of the Entities split IDs, not by rounding to 30K.",
            "Its exact ID equivalence to ChatIR's Flickr search space has not been established.",
            "ImageScope's Flickr TIR comparison requires the 1K gallery; a larger interactive gallery is a separate evaluation track.",
            "Published image/metadata licenses and attribution remain those of the upstream datasets.",
            "Official initial captions are retained as query inputs and must not be copied into indexed descriptions or facts.",
            "This preparation does not itself run or validate the E3 pipeline.",
        ],
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")
    for manifest in manifests:
        print(f"{manifest['path']}: {manifest['count']:,} {manifest['kind']} records", flush=True)
    print("Checks:", json.dumps(checks, ensure_ascii=True), flush=True)
    print("Audit:", SUMMARY_PATH, flush=True)


if __name__ == "__main__":
    main()
