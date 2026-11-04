"""Audit QVFS fact document frequency using saved E3 histories and local DB facts.

Contexts use the retrieval immediately BEFORE each refinement, which is the
retrieval QVFS actually inspected. Larger evidence sets are diagnostics on the
same saved history, not reruns of the interactive experiment.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Services.QVFSService import QVFS


DEFAULT_INPUTS = [
    "e3_gemma12b_qwenvl_train_2000_t5_fusion_a09.json",
    "e3_gemma12b_qwenvl_train_2000_t5_siglip_fusion_a09.json",
]
FACT_LIMITS = {"visual_facts": 12, "positive_facts": 8, "negative_facts": 8, "uncertain_facts": 5}


def normalize_path(value: Any) -> str:
    return str(value or "").replace("\\", "/").lstrip("./").strip()


def load_contexts(path: Path, method: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    config = payload["config"]
    dataset = config.get("dataset") or "visdial"
    backend = config.get("embedding_backend") or ("siglip" if "siglip" in path.name else "clip")
    contexts = []
    failed = 0
    successful = 0
    for sample_index, sample in enumerate(payload["results"]):
        if sample.get("error"):
            failed += 1
            continue
        successful += 1
        turns = sample["methods"][method]["turns"]
        for previous, turn in zip(turns, turns[1:]):
            if turn.get("interaction_action") == "stop_found" or turn.get("rank_change") == "stopped_found":
                continue
            paths = [normalize_path(image_id) for image_id in previous["top_ids"]]
            recorded = turn.get("candidate_evidence_top_ids")
            if recorded and paths[:len(recorded)] != [normalize_path(value) for value in recorded]:
                raise ValueError(f"Evidence/history alignment mismatch: {path}, sample {sample_index}, turn {turn['turn']}")
            if int(turn["turn"]) != int(previous["turn"]) + 1:
                raise ValueError("Expected consecutive turns")
            contexts.append({"sample_index": sample_index, "turn": int(turn["turn"]), "image_paths": paths})
    if not contexts:
        raise ValueError(f"No active QVFS contexts in {path}")
    return {
        "dataset": dataset, "backend": backend, "path": str(path.resolve()),
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "original_evidence_top_k": int(config["evidence_top_k"]),
        "attempted_samples": len(payload["results"]), "successful_samples": successful,
        "failed_samples": failed, "contexts": contexts,
    }


def pool_statistics(candidate_fact_keys: list[list[str]]) -> dict[str, Any]:
    size = len(candidate_fact_keys)
    if size < 2:
        raise ValueError("Use at least two evidence candidates")
    df = Counter()
    for keys in candidate_fact_keys:
        df.update(key for key in set(keys) if key)
    occurrences = np.zeros(size + 1, dtype=np.int64)
    distinct = np.zeros(size + 1, dtype=np.int64)
    empty = 0
    varied = 0
    eligible = 0
    with_facts = 0
    for keys in candidate_fact_keys:
        frequencies = [max(1, min(size, df.get(key, 1))) for key in keys]
        occurrences += np.bincount(frequencies, minlength=size + 1)
        empty += sum(not key for key in keys)
        with_facts += bool(keys)
        if len(frequencies) >= 2:
            eligible += 1
            varied += len(set(frequencies)) > 1
    for frequency in df.values():
        distinct[frequency] += 1
    return {
        "occurrences": occurrences, "distinct": distinct,
        "empty_normalized_fact_occurrences": empty,
        "candidate_occurrences_with_facts": with_facts,
        "candidate_occurrences_with_at_least_two_facts": eligible,
        "candidate_occurrences_with_varying_discriminativeness": varied,
    }


def load_annotations(paths: set[str], dataset: str, engine: Any) -> tuple[dict[str, list[str]], dict[str, Any]]:
    from sqlalchemy import inspect, text

    table = "VisDialTargetAnnotations" if dataset == "visdial" else "Flickr30KTargetAnnotations"
    if table not in inspect(engine).get_table_names():
        raise ValueError(f"Local annotation table is unavailable: {table}")
    qvfs = QVFS(embedding_service=None)
    keys_by_image = {}
    duplicate_rows = 0
    digest = hashlib.sha256()
    ordered = sorted(paths)
    columns = ', '.join('"' + field + '"' for field in FACT_LIMITS)
    statement = text(f'SELECT "image_path", {columns} FROM "{table}" WHERE "image_path" = ANY(:paths) ORDER BY "ID"')
    with engine.connect() as connection:
        for offset in range(0, len(ordered), 2000):
            rows = connection.execute(statement, {"paths": ordered[offset:offset + 2000]}).mappings()
            for row in rows:
                image_path = normalize_path(row["image_path"])
                evidence = {field: (row[field] or [])[:limit] for field, limit in FACT_LIMITS.items()}
                facts = qvfs.evidence_facts(evidence)
                if image_path in keys_by_image:
                    duplicate_rows += 1
                keys_by_image[image_path] = [qvfs.normalized_fact_key(fact) for fact in facts]
            if offset % 10000 == 0:
                print(f"Annotations: {min(offset + 2000, len(ordered)):,}/{len(ordered):,}", flush=True)
    for path in ordered:
        digest.update(json.dumps([path, keys_by_image.get(path)], ensure_ascii=True).encode())
    missing = sorted(paths - keys_by_image.keys())
    return keys_by_image, {
        "table": table, "referenced_unique_images": len(paths),
        "matched_unique_images": len(keys_by_image), "missing_unique_images": len(missing),
        "duplicate_image_path_rows": duplicate_rows,
        "normalized_annotation_sha256": digest.hexdigest(),
        "provenance": "current local DB snapshot, not an archived server annotation snapshot",
        "missing_image_paths": missing,
    }


def summarize_histogram(histogram: np.ndarray, size: int) -> dict[str, Any]:
    count = int(histogram.sum())
    frequencies = np.arange(len(histogram), dtype=np.float64)
    scores = (size - frequencies) / (size - 1)
    mean_score = float(np.dot(histogram, scores) / count) if count else None
    return {
        "count": count,
        "df_1_fraction": float(histogram[1] / count) if count else None,
        "df_gt_1_fraction": float(histogram[2:].sum() / count) if count else None,
        "mean_df": float(np.dot(histogram, frequencies) / count) if count else None,
        "mean_discriminativeness": mean_score,
        "std_discriminativeness": float(np.sqrt(np.dot(histogram, (scores - mean_score) ** 2) / count)) if count else None,
    }


def analyze(run: dict[str, Any], size: int, facts: dict[str, list[str]]) -> dict[str, Any]:
    cache = {}
    totals = {"occurrences": np.zeros(size + 1, dtype=np.int64), "distinct": np.zeros(size + 1, dtype=np.int64)}
    for field in ("empty_normalized_fact_occurrences", "candidate_occurrences_with_facts",
                  "candidate_occurrences_with_at_least_two_facts", "candidate_occurrences_with_varying_discriminativeness"):
        totals[field] = 0
    for context in run["contexts"]:
        pool = tuple(context["image_paths"][:size])
        if len(pool) != size:
            raise ValueError(f"Saved results cannot supply a top-{size} evidence pool")
        if pool not in cache:
            cache[pool] = pool_statistics([facts.get(path, []) for path in pool])
        for field, value in cache[pool].items():
            totals[field] += value
    eligible = totals["candidate_occurrences_with_at_least_two_facts"]
    return {
        "dataset": run["dataset"], "backend": run["backend"], "evidence_size": size,
        "status": "original evidence size" if size == run["original_evidence_top_k"] else "counterfactual on fixed original histories",
        "active_qvfs_contexts": len(run["contexts"]), "unique_evidence_pools": len(cache),
        "candidate_fact_occurrences": summarize_histogram(totals["occurrences"], size),
        "distinct_normalized_facts_per_pool": summarize_histogram(totals["distinct"], size),
        "histogram": [{"df": i, "candidate_fact_occurrences": int(totals["occurrences"][i]),
                       "distinct_normalized_facts_per_pool": int(totals["distinct"][i])} for i in range(1, size + 1)],
        **{key: int(value) for key, value in totals.items() if key not in {"occurrences", "distinct"}},
        "within_candidate_variation_fraction": totals["candidate_occurrences_with_varying_discriminativeness"] / eligible if eligible else None,
    }


def write_reports(report: dict[str, Any], output: Path) -> None:
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    rows = []
    for result in report["results"]:
        for entry in result["histogram"]:
            rows.append({"dataset": result["dataset"], "backend": result["backend"],
                         "evidence_size": result["evidence_size"], "status": result["status"], **entry})
    with (output / "df_histogram.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# QVFS Document Frequency Audit", "",
        "Normalization: lowercase, regex `[a-z0-9]+`, discard tokens of length <= 2 and the fixed "
        "QVFS stop-word list, deduplicate tokens, sort them, and join with one space. "
        "Matching is equality of the entire normalized token set, without stemming, lemmatization, "
        "synonym expansion, phrase extraction, or embedding matching.", "",
        "Only active refinement calls are counted. Each pool comes from the retrieval immediately "
        "before that call, not the results after applying feedback. Repeated real calls are retained. "
        "Facts use the same pre-QVFS field caps (12 visual, 8 positive, 8 negative, 5 uncertain) and "
        "case-insensitive raw-string deduplication as the current code.", "",
        "Evidence size 10 reproduces the configured candidate count. Size 50 is a diagnostic on "
        "the same original histories; no interaction was rerun and no retrieval metric is updated.", "",
        "The annotation source is the current local DB, not an archived export of the server facts "
        "used at experiment time. Matching coverage and a normalized annotation hash are recorded "
        "in summary.json. The numbers should be verified against that server snapshot before "
        "being presented as exact historical experiment statistics.", "",
        "| Dataset | Backbone | Evidence size | QVFS calls | Candidate-fact occurrences | df=1 | df>1 | Mean D | Std D | Candidates with varying D* |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in report["results"]:
        stats = result["candidate_fact_occurrences"]
        variation = result["within_candidate_variation_fraction"]
        lines.append(
            f"| {result['dataset']} | {result['backend'].upper()} | {result['evidence_size']} | "
            f"{result['active_qvfs_contexts']:,} | {stats['count']:,} | {100 * stats['df_1_fraction']:.2f}% | "
            f"{100 * stats['df_gt_1_fraction']:.2f}% | {stats['mean_discriminativeness']:.4f} | "
            f"{stats['std_discriminativeness']:.4f} | {100 * variation:.2f}% |"
        )
    lines.extend([
        "", "## Alternative Denominator: Unique Normalized Facts", "",
        "Count each nonempty normalized fact once per evidence pool, rather than once for "
        "each candidate in which it occurs. Shared facts therefore receive less weight in "
        "this denominator than in the scored-occurrence denominator above.", "",
        "| Dataset | Backbone | Evidence size | Distinct fact/pool occurrences | df=1 | df>1 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for result in report["results"]:
        stats = result["distinct_normalized_facts_per_pool"]
        lines.append(
            f"| {result['dataset']} | {result['backend'].upper()} | {result['evidence_size']} | "
            f"{stats['count']:,} | {100 * stats['df_1_fraction']:.2f}% | {100 * stats['df_gt_1_fraction']:.2f}% |"
        )
    lines.extend([
        "", "*Among candidate occurrences with at least two facts. Variation means that their "
        "facts receive at least two different discriminativeness scores. This is a descriptive "
        "measure of whether the component can distinguish facts inside a candidate, not proof "
        "that it improves target retrieval.", "",
        "The main fractions count each candidate-fact occurrence scored by QVFS. A candidate "
        "counts at most once toward df for any normalized key. A second histogram counts each "
        "distinct normalized fact once per evidence pool; both denominators are retained in the JSON/CSV.", "",
        "Facts with empty normalized content are separately counted. Consistent with the code, "
        "they are absent from the df dictionary and receive the fallback effective df=1; "
        "the main occurrence histogram retains them.", "",
        f"Elapsed time: {report['elapsed_seconds']:.2f} seconds. No LLM or GPU inference was run.", "",
    ])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", default=[PROJECT_ROOT / name for name in DEFAULT_INPUTS])
    parser.add_argument("--evidence-sizes", type=int, nargs="+", default=[10, 50])
    parser.add_argument("--method", default="rair_full_qvfs")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "qvfs_document_frequency")
    args = parser.parse_args()
    if any(size < 2 for size in args.evidence_sizes):
        parser.error("Evidence sizes must be >= 2")
    from sqlalchemy import create_engine
    from config import ConfigDB

    start = time.perf_counter()
    runs = [load_contexts(path, args.method) for path in args.input]
    engine = create_engine(ConfigDB.SQLALCHEMY_DATABASE_URI, connect_args={"connect_timeout": 5})
    annotations = {}
    provenance = {}
    for dataset in sorted({run["dataset"] for run in runs}):
        paths = {path for run in runs if run["dataset"] == dataset for context in run["contexts"]
                 for path in context["image_paths"][:max(args.evidence_sizes)]}
        annotations[dataset], provenance[dataset] = load_annotations(paths, dataset, engine)
    results = []
    for run in runs:
        for size in sorted(set(args.evidence_sizes)):
            result = analyze(run, size, annotations[run["dataset"]])
            results.append(result)
            print(f"{run['dataset']}/{run['backend']} K={size}: df>1={100 * result['candidate_fact_occurrences']['df_gt_1_fraction']:.2f}%", flush=True)
    report = {
        "normalization": {"regex": "[a-z0-9]+", "lowercase": True, "minimum_token_length": 3,
                          "stopwords": sorted(QVFS.DEFAULT_STOPWORDS), "token_deduplication": True,
                          "sorted_token_key": True, "lemmatization": False, "stemming": False,
                          "phrase_extraction": False, "semantic_matching": False},
        "qvfs_source_sha256": hashlib.sha256((PROJECT_ROOT / "Services" / "QVFSService.py").read_bytes()).hexdigest(),
        "inputs": [{key: value for key, value in run.items() if key != "contexts"} for run in runs],
        "annotation_provenance": provenance, "results": results,
        "elapsed_seconds": time.perf_counter() - start,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_reports(report, args.output_dir)
    print(f"Wrote {args.output_dir / 'report.md'} ({report['elapsed_seconds']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
