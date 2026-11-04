"""Recompute raw cosine distributions on the top results saved by E3.

This is a descriptive analysis of the original retrieval trajectories. It does
not rerun the user simulator, change rankings, or reconstruct the pre-fusion
candidate pools, which E3 does not save in its result JSON files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, Optional

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUTS = [
    "e3_gemma12b_qwenvl_train_2000_t5_fusion_a09.json",
    "e3_gemma12b_qwenvl_train_2000_t5_siglip_fusion_a09.json",
    "e3_flickr_clip_train_2000_t5_fusion_a09.json",
    "e3_flickr_siglip_train_2000_t5_fusion_a09.json",
]
SCHEMA_VERSION = 1


@dataclass
class Retrieval:
    sample_index: int
    target_id: str
    turn: int
    query: str
    image_ids: list[str]
    captions: list[str]
    logged_scores: list[float]


def read_run(path: Path, method: str, limit: Optional[int] = None) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    config = payload["config"]
    if config.get("retrieval_index") != "fusion":
        raise ValueError(f"Expected a fusion run: {path}")
    backend = config.get("embedding_backend") or (
        "siglip" if "siglip" in path.name.lower() else "clip"
    )
    dataset = config.get("dataset") or "visdial"
    if backend not in {"clip", "siglip"} or dataset not in {"visdial", "flickr30k"}:
        raise ValueError(f"Unsupported dataset/backbone: {dataset}/{backend}")
    model_name = config.get("embedding_model") or config.get(f"{backend}_model")
    if not model_name:
        model_name = (
            "openai/clip-vit-base-patch32" if backend == "clip"
            else "google/siglip-base-patch16-224"
        )
    alpha = float(config["fusion_alpha"])
    if not 0 <= alpha <= 1:
        raise ValueError(f"Invalid fusion_alpha: {alpha}")

    records = []
    errors = 0
    stop_markers = 0
    successful_samples = 0
    for sample_index, result in enumerate(payload["results"]):
        if result.get("error"):
            errors += 1
            continue
        methods = result.get("methods", {})
        if method not in methods:
            raise ValueError(f"Missing method {method}, sample {sample_index}: {path}")
        successful_samples += 1
        for turn in methods[method]["turns"]:
            if (
                turn.get("interaction_action") == "stop_found"
                or turn.get("rank_change") == "stopped_found"
            ):
                stop_markers += 1
                continue
            image_ids = list(turn["top_ids"])
            captions = list(turn["top_captions"])
            scores = list(turn["top_scores"])
            if not image_ids or len({len(image_ids), len(captions), len(scores)}) != 1:
                raise ValueError(f"Misaligned results, sample {sample_index}, turn {turn['turn']}")
            if not all(isinstance(caption, str) for caption in captions):
                raise ValueError(f"Non-text caption, sample {sample_index}")
            records.append(
                Retrieval(
                    sample_index=sample_index,
                    target_id=str(result.get("image_id", "")),
                    turn=int(turn["turn"]),
                    query=turn["query"],
                    image_ids=image_ids,
                    captions=captions,
                    logged_scores=[float(score) for score in scores],
                )
            )
    if limit is not None:
        records = records[:limit]
    if not records:
        raise ValueError(f"No retrievals to analyze: {path}")
    return {
        "path": path,
        "dataset": dataset,
        "backend": backend,
        "model_name": model_name,
        "alpha": alpha,
        "config": config,
        "records": records,
        "attempted_samples": len(payload["results"]),
        "successful_samples": successful_samples,
        "failed_samples": errors,
        "excluded_stop_markers": stop_markers,
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "pilot_limit": limit,
    }


def describe(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Scores must be nonempty and finite")
    quantiles = np.percentile(values, [5, 50, 95])
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
        "min": float(values.min()),
        "p05": float(quantiles[0]),
        "median": float(quantiles[1]),
        "p95": float(quantiles[2]),
        "max": float(values.max()),
    }


def paired_cosines(
    query_embeddings: np.ndarray,
    image_embeddings: np.ndarray,
    caption_embeddings: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    image_scores = np.einsum("ij,ij->i", query_embeddings, image_embeddings)
    caption_scores = np.einsum("ij,ij->i", query_embeddings, caption_embeddings)
    for scores in (image_scores, caption_scores):
        if not np.isfinite(scores).all() or np.any(np.abs(scores) > 1.00001):
            raise ValueError("Invalid cosine scores; check embedding normalization")
    return image_scores, caption_scores


def digest_manifest(items: list[str], metadata: dict[str, Any]) -> str:
    encoded = json.dumps([items, metadata], ensure_ascii=True, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def audit_score_pairs(path: Path, alpha: float) -> dict[str, Any]:
    threshold = 0.005
    output = path.with_name(path.stem.replace("_score_pairs", "_validation_outliers") + ".csv")
    with np.load(path, allow_pickle=False) as pairs:
        image_scores = pairs["image_scores"]
        text_scores = pairs["caption_scores"]
        logged_scores = pairs["logged_fused_scores"]
        recomputed = alpha * image_scores + (1 - alpha) * text_scores
        errors = np.abs(recomputed - logged_scores)
        outliers = np.flatnonzero(errors > threshold)
        fields = ["sample_index", "turn", "result_rank", "image_id", "query", "caption",
                  "image_cosine", "text_cosine", "logged_fused", "recomputed_fused", "absolute_error"]
        with output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            if len(outliers):
                images = pairs["image_ids"]
                texts = pairs["texts"]
                image_indices = pairs["image_indices"]
                query_indices = pairs["query_text_indices"]
                caption_indices = pairs["caption_text_indices"]
                samples, turns, ranks = pairs["samples"], pairs["turns"], pairs["result_ranks"]
                for index in outliers[np.argsort(-errors[outliers])]:
                    writer.writerow({
                        "sample_index": int(samples[index]), "turn": int(turns[index]),
                        "result_rank": int(ranks[index]), "image_id": str(images[image_indices[index]]),
                        "query": str(texts[query_indices[index]]), "caption": str(texts[caption_indices[index]]),
                        "image_cosine": float(image_scores[index]), "text_cosine": float(text_scores[index]),
                        "logged_fused": float(logged_scores[index]), "recomputed_fused": float(recomputed[index]),
                        "absolute_error": float(errors[index]),
                    })
    return {
        "audit_threshold": threshold,
        "pairs_above_threshold": int(len(outliers)),
        "fraction_above_threshold": float(len(outliers) / len(errors)),
        "threshold_exceedance_counts": {
            str(value): int((errors > value).sum()) for value in (0.001, 0.003, 0.005, 0.01, 0.02)
        },
        "outlier_csv": str(output.resolve()),
        "outliers_retained_in_all_statistics": True,
        "original_server_component_embeddings_available": False,
    }


class LocalEncoder:
    def __init__(self, backend: str, model_name: str, device: str) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoProcessor, CLIPModel

        self.torch = torch
        self.backend = backend
        self.model_name = model_name
        self.device = device
        self.model_dir = Path(snapshot_download(model_name, local_files_only=True))
        self.processor = AutoProcessor.from_pretrained(str(self.model_dir), local_files_only=True)
        loader = CLIPModel if backend == "clip" else AutoModel
        self.model = loader.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model = self.model.eval().to(device=device, dtype=torch.float32)
        self.metadata = {
            "schema_version": SCHEMA_VERSION,
            "backend": backend,
            "model_name": model_name,
            "model_revision": self.model_dir.name,
            "torch_version": version("torch"),
            "transformers_version": version("transformers"),
            "precision": "float32",
            "normalization": "L2, followed by dot product",
            "tf32": False,
        }

    def normalized(self, output: Any) -> np.ndarray:
        import torch.nn.functional as functional

        if not self.torch.is_tensor(output):
            for attribute in ("text_embeds", "image_embeds", "pooler_output"):
                if getattr(output, attribute, None) is not None:
                    output = getattr(output, attribute)
                    break
            else:
                raise TypeError(f"Unsupported encoder output: {type(output)!r}")
        features = functional.normalize(output.float(), dim=-1)
        return features.detach().cpu().numpy().astype(np.float32, copy=False)

    def encode_texts(self, texts: list[str], batch_size: int, cache: Path) -> np.ndarray:
        metadata = {**self.metadata, "kind": "text"}
        signature = digest_manifest(texts, metadata)
        cache_file = cache / f"texts_{signature[:20]}.npz"
        if cache_file.exists():
            with np.load(cache_file, allow_pickle=False) as saved:
                embeddings = saved["embeddings"]
                if str(saved["signature"]) != signature or len(embeddings) != len(texts):
                    raise ValueError(f"Invalid text cache: {cache_file}")
            print(f"  Text cache: {len(texts):,} embeddings", flush=True)
            return embeddings

        batches = []
        start = time.perf_counter()
        for offset in range(0, len(texts), batch_size):
            batch = texts[offset:offset + batch_size]
            inputs = self.processor(
                text=batch,
                padding=True if self.backend == "clip" else "max_length",
                truncation=True,
                return_tensors="pt",
            ).to(self.device)
            with self.torch.inference_mode():
                batches.append(self.normalized(self.model.get_text_features(**inputs)))
            done = offset + len(batch)
            if offset == 0 or done == len(texts) or offset // 8192 != done // 8192:
                print(f"  Texts {done:,}/{len(texts):,} ({time.perf_counter() - start:.1f}s)", flush=True)
        embeddings = np.concatenate(batches)
        np.savez(cache_file, embeddings=embeddings, signature=np.array(signature))
        return embeddings

    def read_pixels(self, path: Path) -> np.ndarray:
        from PIL import Image

        with Image.open(path) as image:
            return self.processor.image_processor(
                images=image.convert("RGB"), return_tensors="np"
            )["pixel_values"][0]

    def encode_images(
        self, image_ids: list[str], root: Path, dimension: int,
        batch_size: int, workers: int, cache: Path,
    ) -> np.ndarray:
        metadata = {**self.metadata, "kind": "image", "image_root": str(root.resolve())}
        signature = digest_manifest(image_ids, metadata)
        cache_file = cache / f"images_{signature[:20]}.npy"
        state_file = cache / f"images_{signature[:20]}.json"
        done = 0
        if state_file.exists() and cache_file.exists():
            state = json.loads(state_file.read_text(encoding="utf-8"))
            if state.get("signature") != signature:
                raise ValueError(f"Invalid image cache: {cache_file}")
            done = int(state["completed"])
            if not 0 <= done <= len(image_ids):
                raise ValueError("Invalid image cache checkpoint")
        features = np.lib.format.open_memmap(
            cache_file, mode="r+" if done else "w+", dtype=np.float32,
            shape=(len(image_ids), dimension),
        )
        if features.shape != (len(image_ids), dimension):
            raise ValueError(f"Unexpected image cache shape: {features.shape}")
        if done == len(image_ids):
            print(f"  Image cache: {done:,} embeddings", flush=True)
            return features
        start = time.perf_counter()
        resumed = done
        last_report = start
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for offset in range(done, len(image_ids), batch_size):
                paths = [root / image_id for image_id in image_ids[offset:offset + batch_size]]
                pixels = np.stack(list(executor.map(self.read_pixels, paths)))
                pixel_values = self.torch.from_numpy(pixels).to(self.device)
                with self.torch.inference_mode():
                    vectors = self.normalized(self.model.get_image_features(pixel_values=pixel_values))
                done = offset + len(paths)
                features[offset:done] = vectors
                now = time.perf_counter()
                if offset == resumed or now - last_report >= 20 or done == len(image_ids):
                    features.flush()
                    state_file.write_text(json.dumps({
                        "signature": signature, "completed": done,
                        "total": len(image_ids), "metadata": metadata,
                    }, indent=2), encoding="utf-8")
                    elapsed = now - start
                    speed = (done - resumed) / max(elapsed, 1e-9)
                    eta = (len(image_ids) - done) / max(speed, 1e-9)
                    print(f"  Images {done:,}/{len(image_ids):,}: {speed:.1f}/s, ETA {eta / 60:.1f} min", flush=True)
                    last_report = now
        return features


def analyze_run(run: dict[str, Any], encoder: LocalEncoder, args: argparse.Namespace) -> dict[str, Any]:
    start = time.perf_counter()
    records = run["records"]
    texts = list(dict.fromkeys(
        text for record in records for text in [record.query, *record.captions]
    ))
    image_ids = list(dict.fromkeys(image_id for record in records for image_id in record.image_ids))
    image_root = args.flickr_image_root if run["dataset"] == "flickr30k" else args.visdial_image_root
    print(f"\n{run['dataset']}/{run['backend']}: {len(records):,} retrievals, {len(image_ids):,} images", flush=True)
    text_features = encoder.encode_texts(texts, args.text_batch_size, args.cache_dir)
    image_features = encoder.encode_images(
        image_ids, image_root, text_features.shape[1],
        args.image_batch_size, args.workers, args.cache_dir,
    )
    text_lookup = {text: index for index, text in enumerate(texts)}
    image_lookup = {image_id: index for index, image_id in enumerate(image_ids)}
    pair_count = sum(len(record.image_ids) for record in records)
    image_scores = np.empty(pair_count, dtype=np.float32)
    caption_scores = np.empty(pair_count, dtype=np.float32)
    logged_scores = np.empty(pair_count, dtype=np.float32)
    turn_ids = np.empty(pair_count, dtype=np.int16)
    sample_ids = np.empty(pair_count, dtype=np.int32)
    query_ids = np.empty(pair_count, dtype=np.int32)
    result_ranks = np.empty(pair_count, dtype=np.int16)
    image_indices = np.empty(pair_count, dtype=np.int32)
    caption_indices = np.empty(pair_count, dtype=np.int32)
    offset = 0
    for record in records:
        count = len(record.image_ids)
        selected = slice(offset, offset + count)
        indices = np.array([image_lookup[value] for value in record.image_ids])
        cap_indices = np.array([text_lookup[value] for value in record.captions])
        query_index = text_lookup[record.query]
        queries = np.broadcast_to(text_features[query_index], (count, text_features.shape[1]))
        image_scores[selected], caption_scores[selected] = paired_cosines(
            queries, image_features[indices], text_features[cap_indices]
        )
        logged_scores[selected] = record.logged_scores
        turn_ids[selected] = record.turn
        sample_ids[selected] = record.sample_index
        query_ids[selected] = query_index
        result_ranks[selected] = np.arange(1, count + 1)
        image_indices[selected] = indices
        caption_indices[selected] = cap_indices
        offset += count

    prefix = f"{run['dataset']}_{run['backend']}"
    np.savez_compressed(
        args.output_dir / f"{prefix}_score_pairs.npz",
        image_scores=image_scores, caption_scores=caption_scores,
        logged_fused_scores=logged_scores, turns=turn_ids, samples=sample_ids,
        query_text_indices=query_ids, result_ranks=result_ranks,
        image_indices=image_indices, caption_text_indices=caption_indices,
        texts=np.array(texts), image_ids=np.array(image_ids),
    )
    validation_audit = audit_score_pairs(args.output_dir / f"{prefix}_score_pairs.npz", run["alpha"])
    recomputed_fusion = run["alpha"] * image_scores + (1 - run["alpha"]) * caption_scores
    error = np.abs(recomputed_fusion - logged_scores)
    aggregate = {"text_image": describe(image_scores), "text_text": describe(caption_scores)}
    per_turn = []
    for turn in sorted(set(int(record.turn) for record in records)):
        mask = turn_ids == turn
        per_turn.append({
            "turn": turn,
            "retrievals": sum(record.turn == turn for record in records),
            "text_image": describe(image_scores[mask]),
            "text_text": describe(caption_scores[mask]),
        })
    summary = {
        "dataset": run["dataset"], "backend": run["backend"],
        "source_result": str(run["path"].resolve()), "input_sha256": run["input_sha256"],
        "method": args.method, "encoder": encoder.metadata,
        "image_root": str(image_root.resolve()), "fusion_alpha": run["alpha"],
        "original_fusion_pool_size_per_index": run["config"].get("fusion_pool_size"),
        "scope": "logged top results after fusion; not the pre-fusion candidate pool",
        "scores": "raw, unweighted cosines, independently recomputed locally in float32",
        "attempted_samples": run["attempted_samples"],
        "successful_samples_in_source": run["successful_samples"],
        "failed_samples_in_source": run["failed_samples"],
        "excluded_stop_found_markers": run["excluded_stop_markers"],
        "pilot_retrieval_limit": run["pilot_limit"],
        "retrievals_analyzed": len(records), "pairs": pair_count,
        "unique_queries": len({record.query for record in records}),
        "unique_images": len(image_ids),
        "returned_depth_counts": dict(Counter(len(record.image_ids) for record in records)),
        "aggregate": aggregate, "per_turn": per_turn,
        "fusion_recomputation_absolute_error": describe(error),
        "validation_audit": validation_audit,
        "elapsed_seconds": time.perf_counter() - start,
    }
    print(f"  Done in {summary['elapsed_seconds'] / 60:.2f} min; fusion MAE={error.mean():.6f}", flush=True)
    for kind, stats in aggregate.items():
        print(f"  {kind}: mean={stats['mean']:.4f}, std={stats['std']:.4f}, P05-P95={stats['p05']:.4f}-{stats['p95']:.4f}", flush=True)
    return summary


def write_reports(summaries: list[dict[str, Any]], output: Path, elapsed: float) -> None:
    report = {
        "schema_version": SCHEMA_VERSION,
        "scope": "post-fusion logged retrieval results",
        "protocol": [
            "Use successful original E3 trajectories without selecting on target rank or improvement.",
            "Analyze every saved result of each actual retrieval; exclude stop_found copies.",
            "Repeated/no-op queries are included when E3 actually reran retrieval.",
            "Recompute both cosine scores using the logged query, caption, and original local image.",
            "Use cached pretrained CLIP/SigLIP in float32, L2-normalized embeddings, and no score calibration.",
            "Report pair-weighted empirical distributions; quantiles use NumPy linear interpolation.",
            "Validate against logged fused scores, reporting numerical discrepancies explicitly.",
            "These are conditional top-result distributions, not full-gallery or pre-fusion-pool distributions.",
        ],
        "elapsed_seconds": elapsed, "runs": summaries,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    aggregate_rows = []
    turn_rows = []
    for run in summaries:
        common = {"dataset": run["dataset"], "backend": run["backend"]}
        for kind, stats in run["aggregate"].items():
            aggregate_rows.append({**common, "score_type": kind, **stats})
        for turn in run["per_turn"]:
            for kind in ("text_image", "text_text"):
                turn_rows.append({
                    **common, "turn": turn["turn"], "retrievals": turn["retrievals"],
                    "score_type": kind, **turn[kind],
                })
    for filename, rows in [("aggregate_scores.csv", aggregate_rows), ("turnwise_scores.csv", turn_rows)]:
        with (output / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    lines = [
        "# Fusion Score Distributions", "",
        "Raw cosine scores recomputed locally from the original E3 queries and logged top-50 results. "
        "These distributions are conditional on post-fusion retrieval; the original pre-fusion "
        "top-200-per-index pools were not saved and are not reconstructed here.", "",
        "No user simulator or reasoning LLM was run. The original rankings and metrics were not changed. "
        "All available successful samples are included; failures remain explicitly counted below. "
        "Synthetic `stop_found` records are excluded because they copy a previous retrieval.", "",
        "| Dataset | Backbone | Score | Pairs | Mean | Std | P05 | P95 | Min | Max |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate_rows:
        kind = "Text-image" if row["score_type"] == "text_image" else "Text-text"
        lines.append(
            f"| {row['dataset']} | {row['backend'].upper()} | {kind} | {row['count']:,} | "
            + " | ".join(f"{row[key]:.4f}" for key in ("mean", "std", "p05", "p95", "min", "max"))
            + " |"
        )
    lines.extend([
        "", "## Coverage And Numerical Validation", "",
        "Scores were recomputed with local float32 models. Their weighted sum is compared with the "
        "original logged fusion score; original server precision and library versions may differ.", "",
        "| Dataset | Backbone | Attempted | Successful | Failed | Actual retrievals | Fusion MAE | P95 absolute error | Max absolute error |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for run in summaries:
        error = run["fusion_recomputation_absolute_error"]
        lines.append(
            f"| {run['dataset']} | {run['backend'].upper()} | {run['attempted_samples']} | "
            f"{run['successful_samples_in_source']} | {run['failed_samples_in_source']} | "
            f"{run['retrievals_analyzed']} | {error['mean']:.6f} | {error['p95']:.6f} | {error['max']:.6f} |"
        )
    audited_runs = [run for run in summaries if run.get("validation_audit")]
    if audited_runs:
        lines.extend([
            "", "### Local Reproduction Caveat", "",
            "The `*_validation_outliers.csv` files list every pair whose fusion absolute error exceeds "
            "0.005. This is an audit threshold, not a data exclusion rule. All such pairs remain in "
            "the distributions above. Large individual discrepancies should not automatically be "
            "attributed to ordinary floating-point rounding; the original server embeddings would be "
            "needed to determine their cause. These local statistics are not an exact export of the "
            "server's original component scores.", "",
            "| Dataset | Backbone | Pairs with absolute error > 0.005 | Fraction of pairs |",
            "|---|---|---:|---:|",
        ])
        for run in audited_runs:
            audit = run["validation_audit"]
            lines.append(
                f"| {run['dataset']} | {run['backend'].upper()} | {audit['pairs_above_threshold']} | "
                f"{100 * audit['fraction_above_threshold']:.4f}% |"
            )
    lines.extend([
        "", "## Interpretation", "",
        "L2 normalization of embeddings does not calibrate the empirical distributions of text-image "
        "and text-text scores. Lambda is a coefficient applied to raw cosine scores, not a measured "
        "percentage contribution to ranking. These descriptive statistics do not establish an optimal lambda.", "",
        "The pair-weighted rows include repeated queries from real retrieval calls. Later-turn statistics "
        "describe the sessions still active at those turns and should not be interpreted as a fixed-cohort comparison.", "",
        f"Total elapsed time: {elapsed / 60:.2f} minutes.", "",
        "## Reproduce", "", "```powershell",
        "python Experiments/analyze_fusion_score_distributions.py", "```", "",
        "`summary.json` records input hashes, model revisions, package versions, scope, and counts. "
        "`aggregate_scores.csv` and `turnwise_scores.csv` contain the descriptive statistics. "
        "The per-run `*_score_pairs.npz` files retain paired scores and text/image lookups for auditing. "
        "Embedding caches allow reruns without repeating image inference.", "",
    ])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, default=[PROJECT_ROOT / name for name in DEFAULT_INPUTS])
    parser.add_argument("--method", default="rair_full_qvfs")
    parser.add_argument("--visdial-image-root", type=Path, default=Path("F:/MSCOCO"))
    parser.add_argument("--flickr-image-root", type=Path, default=Path("F:/Flickr/flickr30k-images"))
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "fusion_score_distributions")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image-batch-size", type=int, default=32)
    parser.add_argument("--text-batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit-retrievals", type=int, default=None, help="Pilot only; limits actual retrievals per run.")
    args = parser.parse_args()
    for value in (args.image_batch_size, args.text_batch_size, args.workers):
        if value < 1:
            parser.error("Batch sizes and workers must be positive")
    if args.limit_retrievals is not None and args.limit_retrievals < 1:
        parser.error("--limit-retrievals must be positive")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir = args.cache_dir or args.output_dir / "cache"
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    runs = [read_run(path, args.method, args.limit_retrievals) for path in args.input]
    labels = [(run["dataset"], run["backend"]) for run in runs]
    if len(set(labels)) != len(labels):
        parser.error("Use one input per dataset/backbone in each output directory")
    runs.sort(key=lambda run: (run["backend"], run["dataset"]))
    encoder = None
    summaries = []
    for run in runs:
        if encoder is None or (encoder.backend, encoder.model_name) != (run["backend"], run["model_name"]):
            if encoder is not None:
                del encoder
                torch.cuda.empty_cache()
            print(f"Loading cached model: {run['model_name']}", flush=True)
            encoder = LocalEncoder(run["backend"], run["model_name"], args.device)
        summary = analyze_run(run, encoder, args)
        summaries.append(summary)
        write_reports(summaries, args.output_dir, time.perf_counter() - start)
    print(f"\nFinished in {(time.perf_counter() - start) / 60:.2f} minutes: {args.output_dir / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
