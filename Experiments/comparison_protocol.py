"""Data contracts for comparison design, not an implementation of the baselines."""

from __future__ import annotations

import re
from typing import Any, Iterable

from Experiments.benchmark_protocol import image_key, relative_image_path


def construct_fixed_dialogues(released: list[dict], samples: list[dict], gallery_paths: list[str], condition: str) -> list[dict]:
    if len(released) != len(samples):
        raise ValueError("Released dialogue cohort size differs from official queries")
    by_path = {}
    for item in released:
        path = relative_image_path(item["img"])
        if path in by_path:
            raise ValueError(f"Duplicate released dialogue target: {path}")
        by_path[path] = item
    wanted = {sample["image_path"] for sample in samples}
    if set(by_path) != wanted or not wanted <= set(gallery_paths):
        raise ValueError("Released dialogue targets do not equal the frozen query cohort")
    records = []
    for sample in samples:
        dialogue = by_path[sample["image_path"]].get("dialog")
        if not isinstance(dialogue, list) or len(dialogue) != 11:
            raise ValueError("Expected the initial caption and exactly ten QA entries")
        if any(not isinstance(text, str) or not text.strip() for text in dialogue):
            raise ValueError("All released dialogue entries must be nonempty strings")
        if dialogue[0] != sample["base_caption"]:
            raise ValueError(f"Released initial caption differs from frozen q0: {sample['query_id']}")
        records.append({
            "query_id": sample["query_id"],
            "image_id": sample["image_id"],
            "image_path": sample["image_path"],
            "condition": condition,
            "initial_caption": dialogue[0],
            "feedback_turns": [{"turn": turn, "text": text} for turn, text in enumerate(dialogue[1:], 1)],
        })
    return records


def fixed_feedback_context(record: dict, turn: int) -> dict:
    """Return only the visible prefix; target identifiers and future QA stay out."""
    if type(turn) is not int or not 0 <= turn <= 10:
        raise ValueError("Fixed-feedback turn must be an integer in [0, 10]")
    feedback = record["feedback_turns"]
    if len(feedback) != 10 or [item["turn"] for item in feedback] != list(range(1, 11)):
        raise ValueError("Malformed fixed-feedback dialogue")
    visible = [{"turn": item["turn"], "text": item["text"]} for item in feedback[:turn]]
    return {
        "initial_query": record["initial_caption"],
        "feedback_pairs": visible,
        "latest_user_message": visible[-1]["text"] if visible else record["initial_caption"],
    }


def metadata_jobs(gallery_paths: Iterable[str], dataset: str) -> Iterable[dict]:
    for path in gallery_paths:
        path = relative_image_path(path)
        yield {"image_id": image_key(path, dataset), "image_path": path}


def summarize_fixed_rank_traces(query_ids: list[str], traces: dict[str, list[Any]], gallery_size: int,
                                max_turn: int = 10, ks: tuple[int, ...] = (1, 10, 20, 50)) -> dict:
    """Reference metrics: one-based full ranks, fixed cohort, two cumulative origins."""
    if not query_ids or len(set(query_ids)) != len(query_ids) or gallery_size < 1:
        raise ValueError("Expected a nonempty unique cohort and positive gallery size")
    if set(traces) - set(query_ids):
        raise ValueError("Rank traces contain queries outside the frozen cohort")
    if max_turn < 0 or any(k < 1 for k in ks):
        raise ValueError("Invalid turn or K")
    rows = []
    incomplete = 0
    for query_id in query_ids:
        row = list(traces.get(query_id, []))
        if len(row) > max_turn + 1:
            raise ValueError("Rank trace exceeds the frozen turn budget")
        for rank in row:
            if rank is not None and (type(rank) is not int or not 1 <= rank <= gallery_size):
                raise ValueError("Ranks must be one-based full-gallery integers, or explicit failures (None)")
        incomplete += len(row) < max_turn + 1 or any(rank is None for rank in row)
        rows.append(row + [None] * (max_turn + 1 - len(row)))
    count = len(rows)
    report = {"cohort_size": count, "complete_episodes": count - incomplete,
              "incomplete_episodes": incomplete, "turns": {}}
    for turn in range(max_turn + 1):
        ranks = [row[turn] for row in rows]
        item = {"num_episodes": count, "observed_ranks": sum(rank is not None for rank in ranks),
                "mrr": sum(1 / rank for rank in ranks if rank is not None) / count}
        for k in ks:
            item[f"pointwise_hit@{k}"] = sum(rank is not None and rank <= k for rank in ranks) / count
        item["cumulative_success@10_from_t0"] = sum(
            any(rank is not None and rank <= 10 for rank in row[:turn + 1]) for row in rows
        ) / count
        item["cumulative_success@10_from_t1"] = (
            sum(any(rank is not None and rank <= 10 for rank in row[1:turn + 1]) for row in rows) / count
            if turn else None
        )
        report["turns"][str(turn)] = item
    return report


def audit_metadata(records: Iterable[dict], gallery_paths: list[str], dataset: str, max_facts: int = 12,
                   image_hashes: dict[str, str] | None = None) -> dict:
    """Check coverage and declared uniform provenance, not semantic truthfulness."""
    expected = set(gallery_paths)
    if image_hashes is not None and not expected <= set(image_hashes):
        raise ValueError("Image hash inventory does not cover the entire gallery")
    seen = set()
    policies = set()
    total_facts = 0
    row_fields = {"image_id", "image_path", "description", "visual_facts", "provenance"}
    provenance_fields = {"model_id", "model_revision", "prompt_sha256", "generation_config_sha256",
                         "image_sha256", "input_fields"}
    for record in records:
        if set(record) != row_fields:
            raise ValueError("Metadata rows must contain only the frozen metadata schema, not target/query fields")
        path = relative_image_path(record["image_path"])
        if path not in expected or path in seen or str(record["image_id"]) != image_key(path, dataset):
            raise ValueError(f"Unexpected, duplicate, or mismatched metadata image: {path}")
        if not isinstance(record["description"], str) or not record["description"].strip():
            raise ValueError(f"Missing description: {path}")
        facts = record["visual_facts"]
        if not isinstance(facts, list) or not 1 <= len(facts) <= max_facts:
            raise ValueError(f"Expected 1..{max_facts} facts per image: {path}")
        if any(not isinstance(fact, str) or not fact.strip() for fact in facts):
            raise ValueError(f"Invalid fact: {path}")
        if len({" ".join(fact.lower().split()) for fact in facts}) != len(facts):
            raise ValueError(f"Duplicate indexed facts: {path}")
        provenance = record["provenance"]
        if not isinstance(provenance, dict) or set(provenance) != provenance_fields:
            raise ValueError("Missing or unexpected metadata provenance fields")
        if provenance["input_fields"] != ["image_pixels"]:
            raise ValueError("Metadata generation must not receive query captions, QA, or target roles")
        for field in ("prompt_sha256", "generation_config_sha256", "image_sha256"):
            value = provenance[field]
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"Invalid SHA-256: {field}")
        if not all(isinstance(provenance[key], str) and provenance[key].strip() for key in ("model_id", "model_revision")):
            raise ValueError("Metadata model ID and immutable revision are required")
        if not re.fullmatch(r"[0-9a-f]{40}|sha256:[0-9a-f]{64}", provenance["model_revision"]):
            raise ValueError("Use a Hugging Face commit SHA or local weight SHA-256 for the model revision")
        if image_hashes is not None and provenance["image_sha256"] != image_hashes[path]:
            raise ValueError(f"Metadata was generated from different image bytes: {path}")
        policies.add(tuple(provenance[key] for key in ("model_id", "model_revision", "prompt_sha256", "generation_config_sha256")))
        seen.add(path)
        total_facts += len(facts)
    if seen != expected:
        raise ValueError(f"Metadata missing for {len(expected - seen)} gallery images")
    if len(policies) != 1:
        raise ValueError("Targets and distractors must use one uniform declared metadata-generation policy")
    return {"covered_images": len(seen), "total_facts": total_facts, "uniform_declared_policy": True,
            "semantic_grounding_verified": False, "image_hashes_matched_to_inventory": image_hashes is not None}
