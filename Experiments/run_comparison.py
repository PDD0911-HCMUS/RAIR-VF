"""Preflight or run controlled RAIR/ChatIR/ImageScope comparisons. No inference by default."""

import argparse
import hashlib
import importlib.util
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Experiments.baseline_sources import verify_source
from Experiments.benchmark_protocol import PROTOCOL_PATH, canonical_hash, image_coverage, load_manifest, load_track
from Experiments.comparison_protocol import audit_metadata
from scripts.build_benchmark_embeddings import file_hash
from scripts.generate_benchmark_metadata import load_metadata


REVIEW_CHECKS = {"full_ranks_and_failure_denominator_checked", "data_and_metadata_sources_checked",
                 "tokens_context_latency_and_memory_checked", "feedback_factuality_and_one_detail_budget_checked",
                 "interface_neutrality_checked"}


def pilot_review_valid(review, binding):
    checks = review.get("checks", {})
    return review.get("binding") == binding and set(checks) == REVIEW_CHECKS and all(value is True for value in checks.values())


def resolved_config(config):
    def walk(value, key=None):
        if isinstance(value, dict):
            return {name: walk(item, name) for name, item in value.items()}
        if isinstance(value, list):
            return [walk(item) for item in value]
        if isinstance(value, str) and key in {"metadata", "shared_metadata", "index_root", "source_root", "blip_root", "cache_root", "checkpoint", "path"}:
            return str((ROOT / value).resolve()) if not Path(value).is_absolute() else value
        return value
    return walk(config)


def model_revision_available(model):
    revision = model.get("revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        return False
    cache = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", Path.home()/".cache/huggingface"))/"hub")
    snapshot = cache / ("models--" + model["model"].replace("/", "--")) / "snapshots" / revision
    return snapshot.is_dir() and (snapshot/"config.json").is_file() and any(snapshot.glob("*.safetensors"))


def worker_environment_ready(model):
    python = shutil.which(model["python"])
    if python is None:
        return False
    try:
        result = subprocess.run([python, "-c", "import importlib.metadata as m; print(m.version('transformers'))"],
                                capture_output=True, text=True, timeout=15, check=True)
        major, minor = [int(value) for value in result.stdout.strip().split(".")[:2]]
        minimum = 50 if "gemma-3" in model["model"] else 49
        return (major, minor) >= (4, minimum)
    except (ValueError, OSError, subprocess.SubprocessError):
        return False


def code_fingerprint():
    paths = [*sorted((ROOT/"Experiments").glob("*.py")), *sorted((ROOT/"Services").glob("*.py")),
             ROOT/"scripts/build_benchmark_embeddings.py", ROOT/"scripts/generate_benchmark_metadata.py"]
    return canonical_hash({path.relative_to(ROOT).as_posix(): file_hash(path) for path in paths})


def preflight(args, benchmark, config):
    checks = {"complete_gallery_images": image_coverage(benchmark["gallery_paths"], args.image_root)["complete"]}
    details = {"images": image_coverage(benchmark["gallery_paths"], args.image_root)}
    method = config[args.method]
    required = {"rair": ["torch", "transformers", "sentencepiece"],
                "chatir": ["torch", "transformers", "timm", "fairscale"],
                "imagescope": ["torch", "transformers", "ray", "vllm", "json_repair"]}[args.method]
    details["packages"] = {name: importlib.util.find_spec(name) is not None for name in required}
    checks["method_dependencies_available"] = all(details["packages"].values())
    if args.method in {"rair"} or args.lane == "adaptive":
        metadata_path = Path(config["shared_metadata"])
        checks["uniform_metadata_complete"] = False
        if metadata_path.is_file():
            try:
                details["metadata"] = audit_metadata(load_metadata(metadata_path), benchmark["gallery_paths"], benchmark["track"]["dataset"])
                checks["uniform_metadata_complete"] = True
            except ValueError as exc:
                details["metadata_error"] = str(exc)
    if args.method == "rair":
        checks["same_metadata_for_index_and_user_display"] = method["metadata"] == config["shared_metadata"]
        checks["frozen_embedding_manifest_exists"] = (Path(method["index_root"])/"manifest.json").is_file()
        checks["reasoning_revision_cached"] = model_revision_available(method["reasoning"])
        checks["reasoning_python_model_support"] = worker_environment_ready({**method["reasoning"], "python": sys.executable})
        checks["declared_evidence_contract"] = method.get("evidence_top_k") == 50 and method.get("fact_top_m") == 4
    if args.method in {"chatir", "imagescope"}:
        details["sources"] = {}
        sources = [("ChatIR", method["source_root"]), ("BLIP", method["blip_root"])] if args.method == "chatir" else [("ImageScope", method["source_root"])]
        for name, path in sources:
            try:
                details["sources"][name] = verify_source(name, path)
                checks[f"source_{name}_verified"] = True
            except ValueError as exc:
                checks[f"source_{name}_verified"] = False
                details["sources"][name] = {"error": str(exc)}
    if args.method == "chatir":
        checks["native_chatir_checkpoint_present"] = Path(method["checkpoint"]).is_file()
        checks["native_chatir_checkpoint_hash_registered"] = bool(re.fullmatch(r"[0-9a-f]{64}", method.get("checkpoint_sha256", "")))
        revision = method.get("bert_tokenizer_revision", "")
        cache = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", Path.home()/".cache/huggingface"))/"hub")
        tokenizer = cache/"models--bert-base-uncased"/"snapshots"/revision
        checks["bert_tokenizer_cache_present"] = bool(re.fullmatch(r"[0-9a-f]{40}", revision)) and (tokenizer/"vocab.txt").is_file()
    if args.method == "imagescope":
        checks["native_model_roles_complete"] = set(method["models"]) == {"llm_path", "mllm_path", "img_cap_model_path", "eval_mllm_path", "clip_path"}
        for role, model in method["models"].items():
            revision = model.get("revision", "")
            checks[f"{role}_pinned_snapshot_present"] = bool(re.fullmatch(r"[0-9a-f]{40}", revision)) and Path(model["path"]).is_dir() and revision in Path(model["path"]).parts
    if args.lane == "adaptive":
        for role in (["user", "questioner"] if args.method == "chatir" else ["user"]):
            checks[f"{role}_revision_registered"] = bool(re.fullmatch(r"[0-9a-f]{40}", config[role].get("revision", "")))
            checks[f"{role}_python_available"] = shutil.which(config[role]["python"]) is not None
            checks[f"{role}_model_cached"] = model_revision_available(config[role])
            checks[f"{role}_python_model_support"] = worker_environment_ready(config[role])
    if args.lane == "fixed":
        protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
        condition = protocol["comparison_design"]["released_dialogues"][args.condition]
        dialogue_path = ROOT/condition["manifest_path"]
        try:
            load_manifest(dialogue_path, "visdial", "fixed_dialogues", 2064, condition["records_sha256"])
            checks["released_dialogue_hash_verified"] = True
        except (ValueError, OSError) as exc:
            checks["released_dialogue_hash_verified"] = False
            details["dialogue_error"] = str(exc)
    return {"schema": "rair_comparison_preflight_v1", "method": args.method, "lane": args.lane,
            "condition": args.condition if args.lane == "fixed" else None,
            "benchmark": benchmark["provenance"], "checks": checks, "details": details,
            "execution_prerequisites_met": all(checks.values()), "pilot_verified": False,
            "published_protocol_equivalence_claimed": False, "model_loaded": False,
            "config_sha256": canonical_hash(config), "code_sha256": code_fingerprint()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method", choices=["rair", "chatir", "imagescope"], required=True)
    parser.add_argument("--lane", choices=["fixed", "adaptive", "tir"], default="fixed")
    parser.add_argument("--condition", choices=["human", "chatgpt_blip2"], default="human")
    parser.add_argument("--track", default="visdial_interactive_primary")
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--pilot", type=int, help="First N official episodes for engineering smoke tests, not tuning.")
    parser.add_argument("--pilot-review", type=Path, help="Human-reviewed, matching pilot approval for a full run.")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    benchmark = load_track(args.track)
    benchmark["provenance"]["feedback_protocol"] = "released_fixed_prefix" if args.lane == "fixed" else "common_adaptive_local_vlm" if args.lane == "adaptive" else "none_single_shot_TIR"
    if args.lane == "fixed" and benchmark["track"]["dataset"] != "visdial":
        parser.error("Released fixed-dialogue conditions exist only for the frozen VisDial track")
    if (args.lane == "tir") != (benchmark["track"]["max_refinement_turns"] == 0):
        parser.error("Use the Flickr TIR track only with lane=tir; do not mix TIR and interaction")
    if args.pilot is not None and not 1 <= args.pilot <= len(benchmark["samples"]):
        parser.error("Pilot size must be positive and within the official cohort")
    config = resolved_config(json.loads(args.config.read_text(encoding="utf-8")))
    args.image_root = args.image_root.expanduser().resolve()
    report = preflight(args, benchmark, config)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    Path(str(args.output_prefix)+".preflight.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not args.execute:
        return 0
    if os.name == "nt":
        parser.error("Execute model comparisons on Ginger; Windows mode is preflight only")
    if not report["execution_prerequisites_met"]:
        parser.error("Preflight failed; no model loaded. Complete the missing gates first")
    image_hashes = {path: file_hash(args.image_root/path) for path in benchmark["gallery_paths"]}
    benchmark["image_inventory_sha256"] = canonical_hash(image_hashes)
    artifacts = {}
    if args.method == "rair" or args.lane == "adaptive":
        artifacts["shared_metadata"] = file_hash(config["shared_metadata"])
    if args.method == "rair":
        artifacts["embedding_manifest"] = file_hash(Path(config["rair"]["index_root"])/"manifest.json")
    environment_lock = {"python": sys.version, "packages": {
        distribution.metadata["Name"]: distribution.version
        for distribution in importlib.metadata.distributions() if distribution.metadata["Name"]}}
    binding = {"method": args.method, "lane": args.lane, "condition": args.condition,
               "track": args.track, "config_sha256": report["config_sha256"], "code_sha256": report["code_sha256"],
               "protocol_sha256": file_hash(PROTOCOL_PATH), "image_inventory_sha256": benchmark["image_inventory_sha256"],
               "artifacts": artifacts, "environment_sha256": canonical_hash(environment_lock)}
    if args.pilot is None:
        if args.pilot_review is None:
            parser.error("A full run requires a matching human-reviewed pilot; start with --pilot 5")
        review = json.loads(args.pilot_review.read_text(encoding="utf-8"))
        if not pilot_review_valid(review, binding):
            parser.error("Pilot review is missing, not approved, or belongs to another configuration")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error("Explicitly expose exactly one allocated GPU using CUDA_VISIBLE_DEVICES")
    import random
    import numpy as np
    seed = int(config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    descriptions = None
    if args.method == "rair" or args.lane == "adaptive":
        records = load_metadata(config["shared_metadata"])
        audit_metadata(records, benchmark["gallery_paths"], benchmark["track"]["dataset"], image_hashes=image_hashes)
        descriptions = {record["image_path"]: record["description"] for record in records}
    if args.pilot:
        benchmark = {**benchmark, "samples": benchmark["samples"][:args.pilot]}
    public_benchmark = {key: value for key, value in benchmark.items() if key != "samples"}
    from Experiments.baseline_adapters import ChatIRAdapter, ImageScopeAdapter, RAIRAdapter
    from Experiments.comparison_engine import evaluate
    from Experiments.model_workers import ModelWorker

    method_config = config[args.method]
    output = Path(str(args.output_prefix)+".json")
    logs = Path(str(args.output_prefix)+".turns.jsonl")
    if output.exists() or logs.exists():
        parser.error("Run output already exists; use a new prefix, do not replace old results")
    if args.method == "chatir":
        questioner = ModelWorker(config["questioner"], task="question") if args.lane == "adaptive" else None
        backend = ChatIRAdapter(method_config, public_benchmark, args.image_root, args.lane, questioner)
    elif args.method == "imagescope":
        backend = ImageScopeAdapter(method_config, public_benchmark, args.image_root, args.lane)
    else:
        backend = RAIRAdapter(method_config, public_benchmark, args.image_root, args.lane)
    dialogues = None
    if args.lane == "fixed":
        protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
        condition = protocol["comparison_design"]["released_dialogues"][args.condition]
        payload = json.loads((ROOT/condition["manifest_path"]).read_text(encoding="utf-8"))
        dialogues = {record["query_id"]: record for record in payload["records"]}
    simulator = ModelWorker(config["user"], args.image_root, "feedback") if args.lane == "adaptive" else None
    torch.cuda.reset_peak_memory_stats()
    with logs.open("x", encoding="utf-8") as stream:
        result = evaluate(benchmark, backend, args.lane, dialogues, simulator, descriptions,
                          max_turn=benchmark["track"]["max_refinement_turns"], log_stream=stream)
    result.update({"benchmark": benchmark["provenance"], "preflight": report, "method": backend.provenance,
                   "condition": args.condition if args.lane == "fixed" else None,
                   "cohort": "engineering_pilot" if args.pilot else "complete_official_cohort",
                   "image_inventory_sha256": benchmark["image_inventory_sha256"], "seed": seed,
                   "run_binding": binding,
                   "environment": {"python": sys.version, "platform": platform.platform(),
                                   "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                                   "gpu": torch.cuda.get_device_name(0),
                                   "packages": subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines()},
                   "parent_process_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "memory_measurement_scope": "parent_only_excludes_Ray_and_user_workers_not_total_GPU_peak"})
    output.write_text(json.dumps(result, ensure_ascii=True, indent=2)+"\n", encoding="utf-8")
    if args.pilot:
        review = {"binding": binding, "checks": {key: False for key in sorted(REVIEW_CHECKS)},
                  "note": "A human must review the pilot; these checks are not auto-approved."}
        Path(str(args.output_prefix)+".pilot_review_template.json").write_text(json.dumps(review, indent=2)+"\n", encoding="utf-8")
    print(f"Comparison result: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
