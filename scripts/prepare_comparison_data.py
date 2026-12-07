"""Freeze comparison inputs and audit coverage; never run models or update a DB."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Experiments.benchmark_protocol import PROTOCOL_PATH, canonical_hash, image_coverage, image_key, load_track
from Experiments.comparison_protocol import audit_metadata, construct_fixed_dialogues, metadata_jobs
from scripts.freeze_benchmark_manifests import EXPECTED_SHA256, SOURCES, parse_list


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def write_immutable(path: Path, content: bytes) -> None:
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Refusing to replace a different frozen artifact: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(content)


def read_pinned_source(url: str, path: Path, expected_sha256: str, fetch: bool) -> bytes:
    if path.is_file():
        content = path.read_bytes()
    elif fetch:
        request = urllib.request.Request(url, headers={"User-Agent": "RAIR-comparison-preparation/1"})
        with urllib.request.urlopen(request, timeout=60) as response:
            content = response.read()
    else:
        raise FileNotFoundError(f"Missing pinned source: {path}; use --fetch to download small metadata/code files")
    if digest(content) != expected_sha256:
        raise ValueError(f"Source hash mismatch, not silently accepted: {url}")
    write_immutable(path, content)
    return content


def manifest_bytes(dataset: str, kind: str, records: list, source_sha256: str) -> bytes:
    payload = {"protocol_version": "v2", "dataset": dataset, "kind": kind, "count": len(records),
               "records_sha256": canonical_hash(records), "source_sha256": source_sha256, "records": records}
    return (json.dumps(payload, ensure_ascii=True, indent=2) + "\n").encode("utf-8")


def verify_images(paths: list[str], root: Path) -> dict:
    from scripts.download_visdial_corpus import inspect_jpeg

    report = image_coverage(paths, root)
    invalid = []
    inventory = []
    for index, path in enumerate(paths, 1):
        if index % 1000 == 0:
            print(f"Image integrity check: {index}/{len(paths)} under {root}", flush=True)
        image_path = root / path
        if not image_path.is_file():
            continue
        try:
            inventory.append({"image_path": path, **inspect_jpeg(image_path)})
        except (OSError, ValueError, SyntaxError) as exc:
            invalid.append({"path": path, "error_type": type(exc).__name__})
    return {**report, "image_integrity_checked": True, "verified_images": len(inventory), "inventory": inventory,
            "invalid_images": len(invalid), "invalid_examples": invalid[:20],
            "complete": report["complete"] and not invalid}


def stage_flickr_tir(source_root: Path, native_root: Path, paths: list[str], csv_content: bytes) -> dict:
    """Make a physical 1K-only image directory: ImageScope lists every directory entry."""
    from scripts.download_visdial_corpus import inspect_jpeg

    if len(set(paths)) != len(paths) or any(Path(path).name != path for path in paths):
        raise ValueError("Native Flickr gallery must contain unique plain filenames")
    csv_path = native_root / "test_1k_flickr.csv"
    if csv_path.exists() and csv_path.read_bytes() != csv_content:
        raise ValueError("Native Flickr CSV differs from the frozen source; no images copied")
    image_dir = native_root / "images"
    if image_dir.exists():
        extras = {entry.name for entry in image_dir.iterdir()} - set(paths)
        if extras:
            raise ValueError(f"Native ImageScope Flickr directory has extra entries: {sorted(extras)[:10]}")
    if any(not (source_root / path).is_file() for path in paths):
        raise ValueError("Source Flickr images do not cover the native TIR gallery")
    image_dir.mkdir(parents=True, exist_ok=True)
    inventory = []
    for path in paths:
        source = source_root / path
        details = inspect_jpeg(source)
        destination = image_dir / path
        if destination.exists():
            if inspect_jpeg(destination)["sha256"] != details["sha256"]:
                raise ValueError(f"Refusing to replace a different native image: {destination}")
        else:
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(prefix=path + "-", suffix=".part", dir=image_dir, delete=False) as stream:
                    temporary = Path(stream.name)
                    with source.open("rb") as reader:
                        shutil.copyfileobj(reader, stream)
                if inspect_jpeg(temporary)["sha256"] != details["sha256"]:
                    raise ValueError(f"Native image copy did not match source: {path}")
                os.replace(temporary, destination)
                temporary = None
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()
        inventory.append({"image_path": path, **details})
    if {entry.name for entry in image_dir.iterdir()} != set(paths):
        raise ValueError("Native Flickr gallery directory does not equal the frozen 1K set")
    write_immutable(native_root / "test_1k_flickr.csv", csv_content)
    return {"native_dataset_root": str(native_root), "images": len(paths), "image_inventory_sha256": canonical_hash(inventory),
            "native_gallery_order": "sorted_filenames", "source_files_modified": False,
            "imagescope_linked_archive_byte_identity_verified": False}


def audit_prior_results(paths: list[Path], target_ids: dict[str, set[str]]) -> dict:
    """Audit target-cohort exposure only, never choose examples from their outcomes."""
    unions = {dataset: set() for dataset in target_ids}
    completed_unions = {dataset: set() for dataset in target_ids}
    files = []
    unclassified = []
    for path in sorted(set(paths)):
        print(f"Prior target-cohort audit: {path.name}", flush=True)
        content = path.read_bytes()
        payload = json.loads(content)
        samples = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(samples, list):
            continue
        dataset = payload.get("config", {}).get("dataset")
        inferred = False
        if dataset is None:
            # These are explicitly named E3 exports; record this inference rather than hiding it.
            dataset = "flickr30k" if "flickr" in path.name.lower() else "visdial"
            inferred = True
        if dataset not in target_ids:
            unclassified.append(str(path))
            continue
        def target_key(sample):
            value = str(sample.get("image_id") or "")
            if value.isdecimal():
                return str(int(value))
            return image_key(sample["image_path"], dataset) if sample.get("image_path") else None

        attempted = {target_key(sample) for sample in samples} - {None}
        completed = {target_key(sample) for sample in samples if not sample.get("error") and sample.get("methods")} - {None}
        overlap = attempted & target_ids[dataset]
        completed_overlap = completed & target_ids[dataset]
        unions[dataset].update(overlap)
        completed_unions[dataset].update(completed_overlap)
        files.append({"path": str(path), "file_sha256": digest(content), "dataset": dataset,
                      "dataset_inferred_from_export_filename": inferred, "attempted_target_images": len(attempted),
                      "overlapping_benchmark_targets": len(overlap),
                      "overlapping_completed_benchmark_targets": len(completed_overlap)})
    return {
        "files_checked": files, "unclassified_files": unclassified,
        "datasets": {dataset: {"distinct_benchmark_targets": len(ids), "prior_attempted_target_overlap": len(unions[dataset]),
                                "prior_completed_target_overlap": len(completed_unions[dataset]),
                                "overlapping_target_ids": sorted(unions[dataset])} for dataset, ids in target_ids.items()},
        "audit_exhaustive_over_all_past_experiments": False,
        "overlap_proves_hyperparameter_tuning_on_each_image": False,
        "outcome_metrics_used_for_selection": False,
        "policy": "do_not_drop_overlaps_from_official_cohort; disclose_history; freeze_now; separate_independent_confirmation_if_needed",
    }


def prepare(fetch: bool = False, visdial_root: Path | None = None, flickr_root: Path | None = None,
            check_image_integrity: bool = False, visdial_metadata: Path | None = None,
            flickr_metadata: Path | None = None, flickr_tir_root: Path | None = None,
            history_paths: list[Path] | None = None) -> dict:
    config = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    design = config["comparison_design"]
    # Existing manifest locks remain authoritative; never infer cohort membership from DB split labels.
    visdial = load_track("visdial_interactive_primary")
    flickr = load_track("flickr_interactive_secondary")
    flickr_tir = load_track("flickr_TIR_optional_control")
    source_report = {}
    raw_sources = {}
    for name in ("chatir_gallery", "plugir_gallery", "chatir_queries", "plugir_queries", "imagescope_flickr_test"):
        url, path = SOURCES[name]
        raw = read_pinned_source(url, path, EXPECTED_SHA256[name], fetch)
        raw_sources[name] = raw
        source_report[name] = {"url": url, "sha256": digest(raw), "path": str(path)}
    if raw_sources["chatir_gallery"] != raw_sources["plugir_gallery"]:
        raise ValueError("ChatIR and PlugIR gallery artifacts are not byte-identical")
    if raw_sources["chatir_queries"] != raw_sources["plugir_queries"]:
        raise ValueError("ChatIR and PlugIR human query artifacts differ")

    artifact_root = PROJECT_ROOT / "datasets" / "VisDial" / "protocol_v2"
    dialogue_report = {}
    for condition, spec in design["released_dialogues"].items():
        raw = read_pinned_source(spec["url"], PROJECT_ROOT / spec["raw_path"], spec["sha256"], fetch)
        records = construct_fixed_dialogues(json.loads(raw), visdial["samples"], visdial["gallery_paths"], condition)
        if canonical_hash(records) != spec["records_sha256"]:
            raise ValueError(f"Derived fixed-dialogue records differ from their lock: {condition}")
        destination = PROJECT_ROOT / spec["manifest_path"]
        content = manifest_bytes("visdial", "fixed_dialogues", records, spec["sha256"])
        write_immutable(destination, content)
        # Native-format inputs, kept separate by dialogue condition; images are not copied or linked here.
        native_dir = artifact_root / "native_inputs" / condition
        write_immutable(native_dir / "Search_Space_val_50k.json", raw_sources["chatir_gallery"])
        write_immutable(native_dir / "VisDial_v1.0_queries_val.json", raw)
        dialogue_report[condition] = {"count": len(records), "qa_entries_per_episode": 10,
                                      "records_sha256": canonical_hash(records), "file_sha256": digest(content),
                                      "manifest_path": str(destination), "native_input_directory": str(native_dir),
                                      "native_layout_contains_images": False, "source_sha256": spec["sha256"]}

    for name, spec in design["reference_sources"].items():
        destination = artifact_root / "reference_sources" / f"{name}.txt"
        raw = read_pinned_source(spec["url"], destination, spec["sha256"], fetch)
        source_report[name] = {"url": spec["url"], "sha256": digest(raw), "path": str(destination),
                               "executed": False, "git_commit_revision_verified": False}

    flickr_artifact_root = PROJECT_ROOT / "datasets" / "Flickr" / "protocol_v2"
    csv_rows = list(csv.DictReader(io.StringIO(raw_sources["imagescope_flickr_test"].decode("utf-8"))))
    if len(csv_rows) != 1000 or any(row["split"] != "test" for row in csv_rows):
        raise ValueError("ImageScope Flickr CSV is not exactly the expected 1K test-image cohort")
    if [row["filename"] for row in csv_rows] != flickr_tir["gallery_paths"]:
        raise ValueError("ImageScope Flickr CSV gallery differs from the frozen manifest")
    caption_pairs = [(row["filename"], caption) for row in csv_rows for caption in parse_list(row["raw"])]
    if caption_pairs != [(sample["image_path"], sample["base_caption"]) for sample in flickr_tir["samples"]]:
        raise ValueError("ImageScope Flickr captions differ from the frozen query manifest")
    write_immutable(flickr_artifact_root / "native_inputs" / "imagescope_TIR" / "test_1k_flickr.csv",
                    raw_sources["imagescope_flickr_test"])
    job_reports = {}
    for dataset, benchmark, destination in [
        ("visdial", visdial, artifact_root / "gallery_metadata_jobs.jsonl"),
        ("flickr30k", flickr, flickr_artifact_root / "gallery_metadata_jobs.jsonl"),
    ]:
        jobs = list(metadata_jobs(benchmark["gallery_paths"], dataset))
        content = "".join(json.dumps(job, sort_keys=True, ensure_ascii=True) + "\n" for job in jobs).encode("utf-8")
        if digest(content) != design["metadata_job_sha256"][dataset]:
            raise ValueError(f"Image-only job bytes differ from the frozen construction contract: {dataset}")
        write_immutable(destination, content)
        job_reports[dataset] = {"count": len(jobs), "path": str(destination), "file_sha256": digest(content),
                                "record_fields": ["image_id", "image_path"], "descriptions_generated": False,
                                "facts_generated": False, "source_gallery_sha256": benchmark["provenance"]["gallery_records_sha256"]}

    image_reports = {}
    metadata_reports = {}
    for dataset, benchmark, root, metadata_path in [
        ("visdial", visdial, visdial_root, visdial_metadata),
        ("flickr30k", flickr, flickr_root, flickr_metadata),
    ]:
        image_hashes = None
        if root is None:
            image_reports[dataset] = {"checked": False, "complete": False}
        else:
            report = (verify_images(benchmark["gallery_paths"], root) if check_image_integrity
                      else {**image_coverage(benchmark["gallery_paths"], root), "image_integrity_checked": False})
            if check_image_integrity:
                inventory = report.pop("inventory")
                content = "".join(json.dumps(row, sort_keys=True) + "\n" for row in inventory).encode("utf-8")
                inventory_path = PROJECT_ROOT / "results" / "protocol_v2" / f"{dataset}_image_inventory_{digest(content)}.jsonl"
                write_immutable(inventory_path, content)
                report["inventory_path"] = str(inventory_path)
                report["inventory_sha256"] = digest(content)
                if report["complete"]:
                    image_hashes = {row["image_path"]: row["sha256"] for row in inventory}
            image_reports[dataset] = {"checked": True, **report}
        if metadata_path is None:
            metadata_reports[dataset] = {"checked": False, "complete": False, "reason": "new uniform metadata not supplied"}
        else:
            with metadata_path.open(encoding="utf-8") as stream:
                report = audit_metadata((json.loads(line) for line in stream if line.strip()), benchmark["gallery_paths"], dataset,
                                        image_hashes=image_hashes)
            metadata_reports[dataset] = {"checked": True, "complete": True, **report, "path": str(metadata_path)}

    native_flickr = {"staged": False, "reason": "pass --stage-flickr-tir-root explicitly on Ginger"}
    if flickr_tir_root is not None:
        if flickr_root is None:
            raise ValueError("--stage-flickr-tir-root requires --flickr-image-root")
        native_flickr = {"staged": True, **stage_flickr_tir(flickr_root, flickr_tir_root, flickr_tir["gallery_paths"],
                                                        raw_sources["imagescope_flickr_test"])}

    history = {"checked": False}
    if history_paths is not None:
        history = {"checked": True, **audit_prior_results(history_paths, {
            "visdial": {sample["image_id"] for sample in visdial["samples"]},
            "flickr30k": {sample["image_id"] for sample in flickr["samples"]},
        })}

    return {
        "design_id": design["design_id"], "preparation_status": "manifest_dialogue_and_job_preparation_verified",
        "evaluation_ready": False, "models_loaded": False, "database_modified": False,
        "large_image_download_performed": False, "sources": source_report, "released_dialogues": dialogue_report,
        "tracks": {name: benchmark["provenance"] for name, benchmark in [
            ("visdial", visdial), ("flickr_large_gallery", flickr), ("flickr_imagescope_TIR", flickr_tir)]},
        "metadata_jobs": job_reports, "images": image_reports, "metadata": metadata_reports,
        "native_flickr_TIR": native_flickr,
        "prior_target_exposure": history,
        "open_implementation_gates": [name for name, passed in design["readiness_gates"].items() if not passed],
        "unverified_claims": ["exact_ChatIR_Flickr_gallery_and_query_equivalence", "published_score_reproduction",
                              "semantic_grounding_of_generated_facts", "complete_server_inventory"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing pinned metadata/code snapshots only; never images/models.")
    parser.add_argument("--visdial-image-root", type=Path)
    parser.add_argument("--flickr-image-root", type=Path)
    parser.add_argument("--verify-images", action="store_true")
    parser.add_argument("--require-complete-images", action="store_true",
                        help="Exit nonzero if either declared corpus still has missing/unverified-invalid image coverage.")
    parser.add_argument("--visdial-metadata", type=Path)
    parser.add_argument("--flickr-metadata", type=Path)
    parser.add_argument("--stage-flickr-tir-root", type=Path,
                        help="Explicitly copy the 1K test images into an isolated native Flickr30K/images directory.")
    parser.add_argument("--audit-prior-results", action="store_true",
                        help="Read local e3_*.json exports under the project root/results to audit target overlap, without using outcome metrics.")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "results" / "protocol_v2" / "comparison_preparation.json")
    args = parser.parse_args()
    if args.require_complete_images and not args.verify_images:
        parser.error("--require-complete-images requires --verify-images, not only filename existence")
    history_paths = None
    if args.audit_prior_results:
        history_paths = list(PROJECT_ROOT.glob("e3_*.json")) + list((PROJECT_ROOT / "results").glob("**/e3_*.json"))
    report = prepare(args.fetch, args.visdial_image_root, args.flickr_image_root, args.verify_images,
                     args.visdial_metadata, args.flickr_metadata, args.stage_flickr_tir_root, history_paths)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"preparation_status": report["preparation_status"], "evaluation_ready": False,
                      "dialogue_conditions": {key: value["count"] for key, value in report["released_dialogues"].items()},
                      "metadata_job_counts": {key: value["count"] for key, value in report["metadata_jobs"].items()},
                      "prior_target_exposure": ({key: {k: v for k, v in value.items() if k != "overlapping_target_ids"}
                                                 for key, value in report["prior_target_exposure"]["datasets"].items()}
                                                if args.audit_prior_results else {"checked": False}),
                      "images": report["images"], "open_implementation_gates": report["open_implementation_gates"],
                      "report": str(args.report)}, indent=2))
    if args.require_complete_images and not all(item.get("complete", False) for item in report["images"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
