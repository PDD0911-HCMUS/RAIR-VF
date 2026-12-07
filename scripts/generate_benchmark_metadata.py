"""Generate uniform image-only descriptions/facts on Ginger; default is plan-only."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Experiments.benchmark_protocol import canonical_hash, image_coverage, image_key, load_track
from Experiments.comparison_protocol import audit_metadata


METADATA_PROMPT = (
    "Inspect this image. Write one short factual global description and 1 to 12 distinct, concise "
    "visual facts about clearly visible objects, attributes, actions, relations, or scene context. "
    "Each fact should state one grounded observation. Do not infer names, intentions, hidden objects, "
    "or unseen details. Do not invent negative facts from uncertainty. Do not repeat facts or pad "
    "the list to reach a fixed count. Return JSON only with description and visual_facts. "
    'Schema: {"description":"...","visual_facts":["..."]}'
)


def metadata_record(path, dataset, image_root, generated, model_id, revision, generation):
    if not isinstance(generated, dict) or set(generated) != {"description", "visual_facts"}:
        raise ValueError("Generator must return only description and visual_facts")
    record = {"image_id": image_key(path, dataset), "image_path": path, **generated,
              "provenance": {"model_id": model_id, "model_revision": revision,
                             "prompt_sha256": hashlib.sha256(METADATA_PROMPT.encode()).hexdigest(),
                             "generation_config_sha256": canonical_hash(generation),
                             "image_sha256": hashlib.sha256((image_root / path).read_bytes()).hexdigest(),
                             "input_fields": ["image_pixels"]}}
    audit_metadata([record], [path], dataset)
    return record


def load_metadata(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", default="visdial_interactive_primary")
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--revision", help="Immutable 40-character Hugging Face commit SHA.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--allow-online", action="store_true", help="Allow explicit model download on Ginger only.")
    args = parser.parse_args()
    benchmark = load_track(args.track)
    paths = benchmark["gallery_paths"]
    coverage = image_coverage(paths, args.image_root)
    print(json.dumps({"plan_only": not args.execute, "images": coverage, "image_jobs": len(paths),
                      "inputs": ["image_pixels"], "max_facts": 12, "model": args.model,
                      "revision": args.revision, "qa_annotations_used": False,
                      "model_loaded": False}, indent=2))
    if not args.execute:
        return 0
    if os.name == "nt":
        parser.error("Run GPU/data generation on Ginger; Windows execution is disabled for this task")
    if not args.revision or not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("An immutable --revision is required before generating data")
    if not coverage["complete"]:
        parser.error("Image coverage is incomplete; do not shrink the benchmark gallery")
    dataset = benchmark["track"]["dataset"]
    if args.output.exists():
        print(json.dumps(audit_metadata(load_metadata(args.output), paths, dataset)))
        raise SystemExit("Existing complete snapshot retained; use a new output path for a new version")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(str(args.output) + ".partial")
    generation = {"max_new_tokens": 768, "do_sample": False, "dtype": "bfloat16"}
    existing = load_metadata(partial) if partial.exists() else []
    if existing:
        subset = [record["image_path"] for record in existing]
        if not set(subset) <= set(paths):
            parser.error("Partial snapshot contains images outside the selected corpus")
        audit_metadata(existing, subset, dataset)
        expected_policy = (args.model, args.revision, hashlib.sha256(METADATA_PROMPT.encode()).hexdigest(), canonical_hash(generation))
        for record in existing:
            provenance = record["provenance"]
            policy = tuple(provenance[key] for key in ("model_id", "model_revision", "prompt_sha256", "generation_config_sha256"))
            if policy != expected_policy or provenance["image_sha256"] != hashlib.sha256((args.image_root / record["image_path"]).read_bytes()).hexdigest():
                parser.error("Partial snapshot belongs to another generation policy or image version")
    from Services.TargetObservationService import TargetObservationService

    model = TargetObservationService(provider="local", model_name=args.model, revision=args.revision,
                                     image_root=str(args.image_root), max_output_tokens=768,
                                     device=args.device, dtype="bfloat16", local_files_only=not args.allow_online)
    completed = {record["image_path"] for record in existing}
    with partial.open("a", encoding="utf-8") as stream:
        for index, path in enumerate(paths, 1):
            if path in completed:
                continue
            last_error = None
            for attempt in range(2):
                try:
                    answer = model.generate_with_image({"image_path": path}, METADATA_PROMPT)
                    data = model._safe_json_loads(answer)
                    record = metadata_record(path, dataset, args.image_root, data, args.model, args.revision, generation)
                    break
                except Exception as exc:
                    last_error = exc
                    if attempt:
                        raise RuntimeError(f"Metadata generation failed for {path}; corpus retained, partial snapshot not finalized") from last_error
            stream.write(json.dumps(record, ensure_ascii=True) + "\n")
            stream.flush()
            print(f"Metadata {index}/{len(paths)}: {path}", flush=True)
    records = load_metadata(partial)
    print(json.dumps(audit_metadata(records, paths, dataset), indent=2))
    partial.rename(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
