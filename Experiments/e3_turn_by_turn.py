import argparse
import asyncio
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import text


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from Experiments.e1_baseline_retrieval import (
    build_rewrite_context,
    compute_gallery_overlap,
    compute_rank,
    load_annotations,
    metrics_from_rank,
    resolve_torch_device,
)
from Experiments.e2_rair_comparison import (
    caption_only_evidence,
    choose_oracle_suggestion,
    rank_change_metrics,
    score_oracle_suggestions,
)
from Database.db_session import SessionLocal
from Services.QVFSService import QVFS
from Experiments.benchmark_protocol import exact_search, image_coverage, load_track, restrict_gallery


logger = logging.getLogger("rair.e3")


def load_scenario(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        scenario = json.load(f)
    if "samples" not in scenario:
        raise ValueError(f"Invalid scenario file, missing samples: {path}")
    return scenario


def load_flickr30k_annotations(split: str, limit: Optional[int], offset: int) -> List[Dict[str, Any]]:
    sql = """
        SELECT "split", "image_id", "image_path", "base_caption", "enriched_caption",
               "visual_facts", "positive_facts", "negative_facts", "uncertain_facts"
        FROM "Flickr30KTargetAnnotations"
        WHERE "split" = :split
        ORDER BY "ID"
        OFFSET :offset
    """
    params: Dict[str, Any] = {"split": split, "offset": offset}
    if limit is not None and limit >= 0:
        sql += ' LIMIT :limit'
        params["limit"] = limit

    with SessionLocal() as session:
        rows = session.execute(text(sql), params).all()

    return [
        {
            "split": row.split,
            "dialog_index": None,
            "image_id": row.image_id,
            "image_path": row.image_path,
            "base_caption": row.base_caption,
            "enriched_caption": row.enriched_caption,
            "visual_facts": row.visual_facts or [],
            "positive_facts": row.positive_facts or [],
            "negative_facts": row.negative_facts or [],
            "uncertain_facts": row.uncertain_facts or [],
        }
        for row in rows
    ]


def scenario_samples(scenario: Dict[str, Any]) -> List[Dict[str, Any]]:
    samples = []
    for item in scenario.get("samples", []):
        target_facts = item.get("target_facts") or []
        samples.append(
            {
                "split": item.get("split"),
                "dialog_index": item.get("dialog_index"),
                "image_id": item.get("image_id"),
                "image_path": item.get("image_path"),
                "base_caption": item.get("base_caption") or item.get("initial_query") or "",
                "enriched_caption": item.get("enriched_caption") or "",
                "visual_facts": target_facts,
                "positive_facts": item.get("positive_facts") or target_facts,
                "negative_facts": item.get("negative_facts") or [],
                "uncertain_facts": item.get("uncertain_facts") or [],
                "scenario_sample_id": item.get("sample_id"),
            }
        )
    return samples


def load_e3_samples(args: argparse.Namespace) -> tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    benchmark = getattr(args, "benchmark", None)
    if benchmark is not None:
        samples = benchmark["samples"][args.offset :]
        if args.limit is not None and args.limit >= 0:
            samples = samples[: args.limit]
        return samples, None

    if args.scenario:
        scenario = load_scenario(args.scenario)
        samples = scenario_samples(scenario)
        if args.offset:
            samples = samples[args.offset :]
        if args.limit is not None and args.limit >= 0:
            samples = samples[: args.limit]
        return samples, scenario

    if args.dataset == "flickr30k":
        return (
            load_flickr30k_annotations(
                split=args.split,
                limit=args.limit,
                offset=args.offset,
            ),
            None,
        )

    return (
        load_annotations(
            split=args.split,
            limit=args.limit,
            offset=args.offset,
        ),
        None,
    )


def build_rewrite_context_from_query(query: str) -> Dict[str, Any]:
    query = str(query or "").strip()
    return {
        "initial_query": query,
        "feedback_pairs": [],
        "pending_suggestions": [],
        "latest_user_message": query,
    }


def build_evidence(
    service: Any,
    method: str,
    query: str,
    image_ids: List[Any],
    captions: List[str],
    scores: List[float],
    evidence_top_k: int,
    fact_top_m: int,
    fact_alpha: float,
    fact_beta: float,
    fact_gamma: float,
    fact_delta: float,
) -> List[Dict[str, Any]]:
    if method == "rair_without_facts":
        return caption_only_evidence(
            image_ids=image_ids,
            captions=captions,
            scores=scores,
            top_k=evidence_top_k,
        )

    evidence = service.build_candidate_evidence(
        image_ids=image_ids,
        captions=captions,
        scores=scores,
        top_k=evidence_top_k,
    )

    if method in {"rair_full_qvfs", "rair_full_qafs"}:
        evidence = QVFS(
            embedding_service=service,
            top_m=fact_top_m,
            alpha=fact_alpha,
            beta=fact_beta,
            gamma=fact_gamma,
            delta=fact_delta,
        ).select(query=query, evidence=evidence)

    return evidence


def strip_evidence_if_needed(turn_record: Dict[str, Any], save_evidence: bool) -> Dict[str, Any]:
    if save_evidence:
        return turn_record

    item = dict(turn_record)
    evidence = item.pop("candidate_evidence", None)
    if evidence is not None:
        item["candidate_evidence_count"] = len(evidence)
        item["candidate_evidence_top_ids"] = [
            candidate.get("image_id") for candidate in evidence[:5]
        ]
    return item


def safe_log_filename(value: Any) -> str:
    text = str(value or "unknown").strip()
    text = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text)
    return text or "unknown"


def dedupe_texts(values: List[Any], limit: Optional[int] = None) -> List[str]:
    cleaned = []
    seen = set()
    for value in values:
        text = str(value or "").strip()
        text = " ".join(text.split()).strip(" ;,.")
        key = text.lower()
        if text and key not in seen:
            cleaned.append(text)
            seen.add(key)
        if limit is not None and len(cleaned) >= limit:
            break
    return cleaned


def normalize_constraint_key(value: Any) -> str:
    text = str(value or "").lower().strip()
    text = text.replace("_", " ").replace("-", " ")
    text = " ".join(text.split())
    text = text.strip(" ;,.")
    text = re.sub(r"^(?:not|no|without|exclude|excluding)\s+", "", text)
    return text


def normalize_negative_constraint(value: Any) -> str:
    text = str(value or "").strip()
    text = text.replace("_", " ").replace("-", " ")
    text = " ".join(text.split())
    text = text.strip(" ;,.")
    text = re.sub(
        r"^(?:not|no|without|exclude|excluding)\s+",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return text


def extract_negative_constraints(values: List[Any]) -> List[str]:
    negatives = []
    for value in values:
        text = str(value or "").strip()
        if not text:
            continue
        for token in text.split():
            if token.startswith("-") and len(token) > 1:
                negatives.append(token[1:].replace("_", " ").replace("-", " "))
        if re.match(r"^(?:not|no|without|exclude|excluding)\s+", text, flags=re.IGNORECASE):
            negatives.append(normalize_negative_constraint(text))
    return dedupe_texts(negatives)


def validate_interaction_state(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Keep the visual constraint memory internally consistent. The simulator may
    behave like a real user and produce inconsistent feedback; RAIR-VF should
    preserve useful memory without letting contradictions enter the next query.
    """
    positive_raw = dedupe_texts(state.get("positive_constraints") or [], limit=16)
    negative_raw = dedupe_texts(
        (state.get("negative_constraints") or [])
        + extract_negative_constraints(positive_raw)
        + extract_negative_constraints(state.get("rejected_constraints") or []),
        limit=16,
    )
    rejected_raw = dedupe_texts(state.get("rejected_constraints") or [], limit=16)

    negative = dedupe_texts(
        [normalize_negative_constraint(item) for item in negative_raw],
        limit=10,
    )
    negative_keys = {normalize_constraint_key(item) for item in negative}
    rejected_keys = {normalize_constraint_key(item) for item in rejected_raw}

    positive = []
    for item in positive_raw:
        key = normalize_constraint_key(item)
        if not key:
            continue
        if key in negative_keys or key in rejected_keys:
            continue
        if re.match(r"^(?:not|no|without|exclude|excluding)\s+", item, flags=re.IGNORECASE):
            continue
        if any(token.startswith("-") and len(token) > 1 for token in item.split()):
            continue
        positive.append(item)

    positive = dedupe_texts(positive, limit=8)
    return {
        "main_intent": positive[0] if positive else state.get("main_intent", ""),
        "positive_constraints": positive,
        "negative_constraints": negative,
        "rejected_constraints": dedupe_texts(rejected_raw, limit=16),
        "uncertain_constraints": dedupe_texts(state.get("uncertain_constraints") or [], limit=8),
    }


def parse_query_constraints_for_state(query: str) -> Dict[str, List[str]]:
    text = str(query or "").strip()
    negative = []
    generic_negative_stoplist = {
        "cartoon",
        "drawing",
        "illustration",
        "painting",
        "photo",
        "digital",
    }
    for token in text.split():
        if token.startswith("-") and len(token) > 1:
            item = token[1:].replace("_", " ").replace("-", " ")
            if normalize_constraint_key(item) not in generic_negative_stoplist:
                negative.append(item)

    positive_text = " ".join(token for token in text.split() if not token.startswith("-"))
    return {
        "positive_constraints": dedupe_texts([positive_text], limit=8),
        "negative_constraints": dedupe_texts(negative, limit=8),
    }


def initialize_interaction_state(initial_query: str) -> Dict[str, Any]:
    constraints = parse_query_constraints_for_state(initial_query)
    return validate_interaction_state({
        "main_intent": constraints["positive_constraints"][0] if constraints["positive_constraints"] else initial_query,
        "positive_constraints": constraints["positive_constraints"],
        "negative_constraints": constraints["negative_constraints"],
        "rejected_constraints": [],
        "uncertain_constraints": [],
    })


def update_interaction_state(
    state: Dict[str, Any],
    user_simulation: Dict[str, Any],
    fallback_query: str,
) -> Dict[str, Any]:
    next_state = {
        "main_intent": state.get("main_intent") or fallback_query,
        "positive_constraints": list(state.get("positive_constraints") or []),
        "negative_constraints": list(state.get("negative_constraints") or []),
        "rejected_constraints": list(state.get("rejected_constraints") or []),
        "uncertain_constraints": list(state.get("uncertain_constraints") or []),
    }

    action = user_simulation.get("action")
    if action == "reject":
        return next_state

    kept = dedupe_texts(user_simulation.get("kept_constraints") or [], limit=16)
    added = dedupe_texts(
        (user_simulation.get("added_constraints") or [])
        + (user_simulation.get("added_target_details") or [])
        + ([str(item.get("sug", "")) if isinstance(item, dict) else str(item)
            for item in user_simulation.get("selected_suggestions", [])]
           if action in {"accept", "combine"} else []),
        limit=16,
    )
    removed = {item.lower() for item in dedupe_texts(user_simulation.get("removed_details") or [])}
    rejected = dedupe_texts(user_simulation.get("rejected_constraints") or [], limit=16)
    negative = dedupe_texts(user_simulation.get("negative_constraints") or [], limit=16)

    positive = next_state["positive_constraints"] + kept + added

    positive = [item for item in positive if item.lower() not in removed]
    positive = [item for item in positive if item.lower() not in {r.lower() for r in rejected}]

    next_state["positive_constraints"] = dedupe_texts(positive, limit=12)
    next_state["negative_constraints"] = dedupe_texts(
        next_state["negative_constraints"] + negative,
        limit=10,
    )
    next_state["rejected_constraints"] = dedupe_texts(
        next_state["rejected_constraints"] + rejected + list(removed),
        limit=16,
    )
    if next_state["positive_constraints"]:
        next_state["main_intent"] = next_state["positive_constraints"][0]
    return validate_interaction_state(next_state)


def compose_query_from_interaction_state(state: Dict[str, Any], fallback_query: str) -> str:
    positives = dedupe_texts(state.get("positive_constraints") or [], limit=4)
    negatives = dedupe_texts(state.get("negative_constraints") or [], limit=4)
    if not positives:
        positives = dedupe_texts([fallback_query], limit=1)

    query = ", ".join(positives)
    if negatives:
        query = f"{query} " + " ".join(f"-{item.replace(' ', '_')}" for item in negatives)
    return query.strip()


def write_sample_conversation_log(
    log_dir: Optional[Path],
    result: Dict[str, Any],
    sample_index: int,
) -> None:
    if log_dir is None:
        return

    log_dir.mkdir(parents=True, exist_ok=True)
    image_id = safe_log_filename(result.get("image_id"))
    dialog_index = safe_log_filename(result.get("dialog_index"))
    log_id = safe_log_filename(result["query_id"]) if result.get("query_id") else image_id
    output_path = log_dir / f"{log_id}.json"
    if output_path.exists():
        output_path = log_dir / f"{image_id}_dialog_{dialog_index}_sample_{sample_index}.json"

    payload = {
        "query_id": result.get("query_id"),
        "image_id": result.get("image_id"),
        "image_path": result.get("image_path"),
        "split": result.get("split"),
        "dialog_index": result.get("dialog_index"),
        "scenario_sample_id": result.get("scenario_sample_id"),
        "base_caption": result.get("base_caption"),
        "raw_initial_query": result.get("raw_initial_query"),
        "initial_query_source": result.get("initial_query_source"),
        "initial_query_latency_ms": result.get("initial_query_latency_ms"),
        "target_observation": result.get("target_observation"),
        "rewritten_query": result.get("rewritten_query"),
        "error": result.get("error"),
        "error_type": result.get("error_type"),
        "methods": {},
    }

    for method, method_result in (result.get("methods") or {}).items():
        turns = method_result.get("turns", [])
        payload["methods"][method] = {
            "initial_query": method_result.get("initial_query"),
            "final_query": method_result.get("final_query"),
            "final": method_result.get("final"),
            "conversation": build_conversation_transcript(turns),
            "turns": turns,
        }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def build_conversation_transcript(turns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    transcript: List[Dict[str, Any]] = []
    for item in turns:
        turn_id = item.get("turn")
        if turn_id == 0:
            transcript.append(
                {
                    "turn": turn_id,
                    "phase": "initial_retrieval",
                    "query": item.get("query"),
                    "interaction_state": item.get("interaction_state"),
                    "rank": item.get("rank"),
                    "mrr": item.get("mrr"),
                    "top_ids": item.get("top_ids", []),
                    "top_captions": item.get("top_captions", []),
                }
            )
            continue

        transcript.append(
            {
                "turn": turn_id,
                "phase": "interaction",
                "system": {
                    "previous_query": item.get("previous_query"),
                    "interaction_state_before": item.get("interaction_state_before"),
                    "diagnosis": item.get("diagnosis", {}),
                    "suggestions": [
                        {
                            "sug": suggestion.get("sug"),
                            "type": suggestion.get("type"),
                            "explain": suggestion.get("explain"),
                            "oracle_overlap": suggestion.get("oracle_overlap"),
                            "oracle_novel_overlap": suggestion.get("oracle_novel_overlap"),
                        }
                        for suggestion in item.get("suggestions", [])
                    ],
                    "candidate_evidence_top_ids": item.get("candidate_evidence_top_ids"),
                },
                "user": {
                    "action": item.get("interaction_action"),
                    "simulation": item.get("user_simulation"),
                    "interaction_state_after": item.get("interaction_state_after"),
                    "rule_based_query": item.get("rule_based_query"),
                    "next_query": item.get("query"),
                    "state_composer_latency_ms": item.get("state_composer_latency_ms"),
                },
                "retrieval_result": {
                    "rank_change": item.get("rank_change"),
                    "rank": item.get("rank"),
                    "mrr": item.get("mrr"),
                    "hit@1": item.get("hit@1"),
                    "hit@5": item.get("hit@5"),
                    "hit@10": item.get("hit@10"),
                    "hit@20": item.get("hit@20"),
                    "top_ids": item.get("top_ids", []),
                    "top_captions": item.get("top_captions", []),
                },
            }
        )
    return transcript


async def run_method_turns(
    service: Any,
    user_simulator: Optional[Any],
    gallery: Dict[str, Any],
    sample: Dict[str, Any],
    method: str,
    initial_query: str,
    turns: int,
    ks: List[int],
    search_depth: int,
    evidence_top_k: int,
    oracle_overlap_threshold: int,
    fact_top_m: int,
    fact_alpha: float,
    fact_beta: float,
    fact_gamma: float,
    fact_delta: float,
    save_evidence: bool,
    selection_policy: str,
    stop_on_hit_k: Optional[int],
    retrieval_index: str,
    fusion_alpha: float,
    fusion_pool_size: int,
) -> Dict[str, Any]:
    current_query = initial_query
    interaction_state = (
        initialize_interaction_state(initial_query)
        if selection_policy == "llm_user_sim"
        else None
    )
    log_depth = search_depth if "benchmark_target_positions" in gallery else max(ks)
    current_ids, current_captions, current_scores, current_rank = retrieve_and_rank(
        service, gallery, sample, current_query, search_depth, retrieval_index, fusion_alpha, fusion_pool_size,
    )
    turn_records = [
        {
            "turn": 0,
            "query": current_query,
            "rank_change": "initial",
            "interaction_state": interaction_state,
            **metrics_from_rank(current_rank, ks),
            "top_ids": current_ids[:log_depth],
            "top_scores": current_scores[:log_depth],
            "top_captions": current_captions[:log_depth],
        }
    ]

    for turn_id in range(1, turns + 1):
        if stop_on_hit_k is not None and current_rank is not None and current_rank <= stop_on_hit_k:
            turn_record = {
                "turn": turn_id,
                "previous_query": current_query,
                "query": current_query,
                "interaction_action": "stop_found",
                "compose_latency_ms": 0,
                "state_composer_latency_ms": 0,
                "rule_based_query": None,
                "query_refinement_policy": "stop_on_hit",
                "interaction_state_before": interaction_state,
                "interaction_state_after": interaction_state,
                "selected_suggestion": None,
                "user_simulation": {
                    "action": "stop_found",
                    "reason": f"target already appears within top {stop_on_hit_k}",
                },
                "suggestions": [],
                "diagnosis": {},
                "candidate_evidence": [],
                "oracle_overlap_threshold": oracle_overlap_threshold,
                "initial_rank": current_rank,
                "refined_rank": current_rank,
                "rank_delta": 0,
                "rank_change": "stopped_found",
                "improved": 0,
                "worsened": 0,
                "unchanged": 1,
                "lost_target": 0,
                "recovered_target": 0,
                **metrics_from_rank(current_rank, ks),
                "top_ids": current_ids[:log_depth],
                "top_scores": current_scores[:log_depth],
                "top_captions": current_captions[:log_depth],
            }
            turn_records.append(strip_evidence_if_needed(turn_record, save_evidence))
            break

        evidence = build_evidence(
            service=service,
            method=method,
            query=current_query,
            image_ids=current_ids,
            captions=current_captions,
            scores=current_scores,
            evidence_top_k=evidence_top_k,
            fact_top_m=fact_top_m,
            fact_alpha=fact_alpha,
            fact_beta=fact_beta,
            fact_gamma=fact_gamma,
            fact_delta=fact_delta,
        )
        reasoning = await service.reasoning(
            history=None,
            input=current_query,
            candidate_evidence=evidence,
            context_state=interaction_state,
        )
        suggestions = reasoning.get("suggestions", [])
        if "benchmark_target_positions" not in gallery:
            suggestions = score_oracle_suggestions(suggestions, sample, current_query=current_query)

        user_simulation = None
        selected = None
        state_composer_latency_ms = 0
        rule_based_query = None
        if selection_policy == "llm_user_sim":
            if user_simulator is None:
                raise ValueError("llm_user_sim requires a UserSimulationService instance")
            user_simulation, compose_latency_ms = await user_simulator.simulate_turn(
                sample=sample,
                current_query=current_query,
                suggestions=suggestions,
                candidate_evidence=evidence,
                turn_id=turn_id,
                interaction_state=interaction_state,
            )
            interaction_action = user_simulation.get("action", "reject")
            if interaction_action == "reject":
                next_query = current_query
                next_interaction_state = interaction_state
            else:
                next_interaction_state = update_interaction_state(
                    state=interaction_state or initialize_interaction_state(current_query),
                    user_simulation=user_simulation,
                    fallback_query=current_query,
                )
                rule_based_query = compose_query_from_interaction_state(
                    state=next_interaction_state,
                    fallback_query=user_simulation.get("refined_query") or current_query,
                )
                next_query, state_composer_latency_ms = await service.compose_query_from_state(
                    interaction_state=next_interaction_state,
                    fallback_query=rule_based_query,
                )
                compose_latency_ms += state_composer_latency_ms
            selected = {
                "user_action": interaction_action,
                "selected_suggestions": user_simulation.get("selected_suggestions", []),
                "kept_constraints": user_simulation.get("kept_constraints", []),
                "added_constraints": user_simulation.get("added_constraints", []),
                "negative_constraints": user_simulation.get("negative_constraints", []),
                "rejected_constraints": user_simulation.get("rejected_constraints", []),
                "added_target_details": user_simulation.get("added_target_details", []),
                "removed_details": user_simulation.get("removed_details", []),
                "reason": user_simulation.get("reason", ""),
            }
            if interaction_action == "reject" or next_query == current_query:
                interaction_action = "no_op"
        else:
            next_interaction_state = interaction_state
            selected = choose_oracle_suggestion(
                suggestions,
                sample,
                current_query=current_query,
                min_overlap=oracle_overlap_threshold,
            )
            interaction_action = "accept" if selected else "no_op"
            if selected:
                next_query, compose_latency_ms = await service.compose_refined_query(
                    current_query=current_query,
                    accepted_suggestion=selected,
                )
            else:
                next_query = current_query
                compose_latency_ms = 0

        if selection_policy == "llm_user_sim" and not next_query:
            next_query = current_query
            compose_latency_ms = 0
            interaction_action = "no_op"

        if selection_policy != "llm_user_sim" and not selected:
            next_query = current_query
            compose_latency_ms = 0

        next_ids, next_captions, next_scores, next_rank = retrieve_and_rank(
            service, gallery, sample, next_query, search_depth, retrieval_index, fusion_alpha, fusion_pool_size,
        )
        turn_record = {
            "turn": turn_id,
            "previous_query": current_query,
            "query": next_query,
            "interaction_action": interaction_action,
            "compose_latency_ms": compose_latency_ms,
            "state_composer_latency_ms": state_composer_latency_ms,
            "rule_based_query": rule_based_query,
            "query_refinement_policy": selection_policy if interaction_action != "no_op" else "no_op",
            "interaction_state_before": interaction_state,
            "interaction_state_after": next_interaction_state,
            "selected_suggestion": selected,
            "user_simulation": user_simulation,
            "suggestions": suggestions,
            "diagnosis": reasoning.get("diagnosis", {}),
            "candidate_evidence": evidence,
            "oracle_overlap_threshold": oracle_overlap_threshold,
            **rank_change_metrics(current_rank, next_rank),
            **metrics_from_rank(next_rank, ks),
            "top_ids": next_ids[:log_depth],
            "top_scores": next_scores[:log_depth],
            "top_captions": next_captions[:log_depth],
        }
        turn_records.append(strip_evidence_if_needed(turn_record, save_evidence))

        current_query = next_query
        interaction_state = next_interaction_state
        current_ids = next_ids
        current_captions = next_captions
        current_scores = next_scores
        current_rank = next_rank

    final_turn = turn_records[-1]
    return {
        "method": method,
        "initial_query": initial_query,
        "final_query": final_turn.get("query"),
        "turns": turn_records,
        "final": {
            key: final_turn.get(key)
            for key in ["rank", "mrr", *[f"hit@{k}" for k in ks]]
        },
    }


async def evaluate_sample(
    service: Any,
    user_simulator: Optional[Any],
    gallery: Dict[str, Any],
    sample: Dict[str, Any],
    methods: List[str],
    turns: int,
    ks: List[int],
    search_depth: int,
    evidence_top_k: int,
    oracle_overlap_threshold: int,
    fact_top_m: int,
    fact_alpha: float,
    fact_beta: float,
    fact_gamma: float,
    fact_delta: float,
    save_evidence: bool,
    selection_policy: str,
    stop_on_hit_k: Optional[int],
    initial_query_source: str,
    retrieval_index: str,
    fusion_alpha: float,
    fusion_pool_size: int,
) -> Dict[str, Any]:
    raw_initial_query = str(sample.get("base_caption") or "").strip()
    if initial_query_source == "auto":
        initial_query_source = (
            "vlm_user" if hasattr(user_simulator, "generate_initial_query") else "base_caption"
        )
    initial_query_latency_ms = 0
    if initial_query_source == "vlm_user":
        if user_simulator is None or not hasattr(user_simulator, "generate_initial_query"):
            raise ValueError("initial_query_source=vlm_user requires a VLM user simulator")
        raw_initial_query, initial_query_latency_ms = await user_simulator.generate_initial_query(sample)

    rewritten_query, _ = await service.rewrite_query(build_rewrite_context_from_query(raw_initial_query))

    method_results = {}
    for method in methods:
        method_results[method] = await run_method_turns(
            service=service,
            user_simulator=user_simulator,
            gallery=gallery,
            sample=sample,
            method=method,
            initial_query=rewritten_query,
            turns=turns,
            ks=ks,
            search_depth=search_depth,
            evidence_top_k=evidence_top_k,
            oracle_overlap_threshold=oracle_overlap_threshold,
            fact_top_m=fact_top_m,
            fact_alpha=fact_alpha,
            fact_beta=fact_beta,
            fact_gamma=fact_gamma,
            fact_delta=fact_delta,
            save_evidence=save_evidence,
            selection_policy=selection_policy,
            stop_on_hit_k=stop_on_hit_k,
            retrieval_index=retrieval_index,
            fusion_alpha=fusion_alpha,
            fusion_pool_size=fusion_pool_size,
        )

    return {
        "query_id": sample.get("query_id"),
        "split": sample.get("split"),
        "dialog_index": sample.get("dialog_index"),
        "image_id": sample.get("image_id"),
        "image_path": sample.get("image_path"),
        "scenario_sample_id": sample.get("scenario_sample_id"),
        "base_caption": sample.get("base_caption"),
        "raw_initial_query": raw_initial_query,
        "initial_query_source": initial_query_source,
        "initial_query_latency_ms": initial_query_latency_ms,
        "target_observation": sample.get("target_observation"),
        "rewritten_query": rewritten_query,
        "methods": method_results,
    }


def retrieve_and_rank(service, gallery, sample, query, depth, strategy, alpha, pool_size):
    if "benchmark_target_positions" in gallery:
        return exact_search(service.embed_texts(query), gallery, sample, depth, strategy, alpha)
    ids, captions, scores = service.faiss_search(
        query_text=query, gallery=gallery, top_k=depth, retrieval_index=strategy,
        fusion_alpha=alpha, fusion_pool_size=pool_size,
    )
    return ids, captions, scores, compute_rank(ids, sample)


def summarize_e3(results: List[Dict[str, Any]], methods: List[str], ks: List[int], turns: int,
                 fixed_cohort: bool = False) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "num_samples": len(results),
        "methods": {},
    }

    for method in methods:
        method_summary = {
            "turns": {},
        }
        for turn_id in range(0, turns + 1):
            turn_items = []
            active_turn_items = []
            for result in results:
                method_result = result.get("methods", {}).get(method)
                if not method_result:
                    continue
                records = method_result.get("turns", [])
                if not records:
                    continue
                if turn_id < len(records):
                    item = records[turn_id]
                    active_turn_items.append(item)
                else:
                    item = records[-1]
                turn_items.append(item)

            denominator = len(results) if fixed_cohort else len(turn_items)
            if not denominator:
                continue

            ranks = [item["rank"] for item in turn_items if item.get("rank") is not None]
            turn_summary: Dict[str, Any] = {
                "num_samples": denominator,
                "active_num_samples": len(active_turn_items),
                "mrr": sum(item.get("mrr", 0.0) for item in turn_items) / denominator,
                "mean_rank_found": (sum(ranks) / len(ranks)) if ranks else None,
                "found_rate": len(ranks) / denominator,
            }
            for k in ks:
                key = f"hit@{k}"
                turn_summary[key] = sum(item.get(key, 0) for item in turn_items) / denominator

            if fixed_cohort:
                completed = sum(bool(result.get("methods", {}).get(method, {}).get("turns")) for result in results)
                turn_summary["completed_samples"] = completed
                turn_summary["failed_samples"] = len(results) - completed
                successes = 0
                for result in results:
                    records = result.get("methods", {}).get(method, {}).get("turns", [])
                    successes += any(item.get("turn", 0) <= turn_id and item.get("rank") is not None
                                     and item["rank"] <= 10 for item in records)
                turn_summary["cumulative_success@10"] = successes / denominator

            interaction_items = [
                item for item in active_turn_items if item.get("turn", 0) > 0
            ]
            if interaction_items:
                active_actions = {"accept", "edit", "combine", "add_detail", "remove_detail"}
                accepted = sum(1 for item in interaction_items if item.get("interaction_action") in active_actions)
                stopped = sum(1 for item in interaction_items if item.get("interaction_action") == "stop_found")
                turn_summary["interaction"] = {
                    "accept_rate": accepted / len(interaction_items),
                    "no_op_rate": 1.0 - (accepted / len(interaction_items)),
                    "stop_found_rate": stopped / len(interaction_items),
                    "edit_rate": (
                        sum(1 for item in interaction_items if item.get("interaction_action") == "edit")
                        / len(interaction_items)
                    ),
                    "combine_rate": (
                        sum(1 for item in interaction_items if item.get("interaction_action") == "combine")
                        / len(interaction_items)
                    ),
                    "improved_rate": sum(item.get("improved", 0) for item in interaction_items) / len(interaction_items),
                    "worsened_rate": sum(item.get("worsened", 0) for item in interaction_items) / len(interaction_items),
                    "lost_target_rate": sum(item.get("lost_target", 0) for item in interaction_items) / len(interaction_items),
                    "recovered_target_rate": sum(item.get("recovered_target", 0) for item in interaction_items) / len(interaction_items),
                    "not_found_rate": (
                        sum(1 for item in interaction_items if item.get("rank_change") == "not_found")
                        / len(interaction_items)
                    ),
                }

            method_summary["turns"][str(turn_id)] = turn_summary

        available_turn_ids = [
            int(turn_id)
            for turn_id in method_summary["turns"].keys()
            if str(turn_id).isdigit()
        ]
        if available_turn_ids:
            method_summary["final"] = method_summary["turns"][str(max(available_turn_ids))]
        else:
            method_summary["final"] = {}
        summary["methods"][method] = method_summary

    return summary


async def main_async(args: argparse.Namespace) -> None:
    methods = list(args.methods)
    ks = sorted(set(args.k))
    search_depth = max(args.search_depth, args.evidence_top_k, max(ks))
    samples, scenario = load_e3_samples(args)
    if not samples:
        raise ValueError("No E3 samples loaded")

    benchmark = getattr(args, "benchmark", None)
    benchmark_report = None
    if benchmark is not None:
        coverage = image_coverage(benchmark["gallery_paths"], Path(args.target_observation_image_root))
        benchmark_report = {
            **benchmark["provenance"], "images": coverage,
            "evaluated_query_episodes": len(samples),
            "cohort": "complete" if len(samples) == len(benchmark["samples"]) else "pilot_subset",
            "max_refinement_turns": args.turns,
            "ranking": "exact_full_gallery",
            "metric_denominator": "all_attempted_episodes_failures_count_as_zero",
        }
        if not coverage["complete"]:
            raise ValueError(f"Incomplete benchmark image coverage: {json.dumps(coverage)}")
        logger.warning("Corpus-aligned run; not a certification of full V2 metadata/QVFS readiness or published-dialogue equivalence")

    from Services.VisDialGPTCLIPService import VisDialGPTCLIPService

    embedding_model = args.siglip_model if args.embedding_backend == "siglip" else args.clip_model
    service = VisDialGPTCLIPService(
        vlm=embedding_model,
        device=args.device,
        reasoning_model=args.local_llm_model if args.llm_provider == "local" else args.reasoning_model,
        embedding_backend=args.embedding_backend,
        embedding_mode=args.embedding_mode or args.split,
        dataset=args.dataset,
    )
    gallery = service.build_gallery()
    if benchmark is not None:
        gallery = restrict_gallery(gallery, benchmark)
        if args.benchmark_preflight_only:
            print(json.dumps({"benchmark": benchmark_report, "embedding_rows": len(gallery["image_id"]),
                              "models_loaded": False, "full_v2_readiness_certified": False}, indent=2))
            return
    overlap = compute_gallery_overlap(samples, gallery)
    if overlap["overlap"] == 0:
        logger.warning("No target images were found in the retrieval gallery. Metrics will be 0.")

    from Services.LocalLLMService import LocalLLMService
    from Services.OpenAIService import OpenAIService
    from Services.TargetObservationService import TargetObservationService
    from Services.UserSimulationService import UserSimulationService
    from Services.VLMUserSimulationService import VLMUserSimulationService

    if args.llm_provider == "local":
        llm_service = LocalLLMService(
            model_name=args.local_llm_model,
            device=args.local_llm_device,
            dtype=args.local_llm_dtype,
            local_files_only=not args.local_llm_online,
            max_new_tokens=args.local_llm_max_new_tokens,
        )
    else:
        llm_service = OpenAIService(model_name=args.reasoning_model)
    service.openai_service = llm_service
    user_simulator = None
    if args.selection_policy == "llm_user_sim":
        if args.user_sim_provider == "vlm":
            user_sim_vlm = TargetObservationService(
                provider="local",
                model_name=args.user_sim_vlm_model,
                image_root=args.target_observation_image_root,
                max_output_tokens=args.user_sim_max_output_tokens,
                device=args.user_sim_vlm_device,
                dtype=args.user_sim_vlm_dtype,
                local_files_only=not args.user_sim_vlm_online,
            )
            user_simulator = VLMUserSimulationService(
                target_vlm=user_sim_vlm,
                max_output_tokens=args.user_sim_max_output_tokens,
                temperature=args.user_sim_temperature,
            )
        else:
            user_simulator = UserSimulationService(
                llm_service=llm_service,
                model_name=args.user_sim_model,
                max_output_tokens=args.user_sim_max_output_tokens,
                temperature=args.user_sim_temperature,
            )
    target_observer = None
    if args.target_observation_provider != "none":
        observation_model = args.target_observation_model
        if not observation_model:
            observation_model = (
                args.local_llm_model
                if args.target_observation_provider == "local"
                else args.reasoning_model
            )
        target_observer = TargetObservationService(
            provider=args.target_observation_provider,
            model_name=observation_model,
            image_root=args.target_observation_image_root,
            max_output_tokens=args.target_observation_max_output_tokens,
            device=args.target_observation_device,
            dtype=args.target_observation_dtype,
            local_files_only=not args.target_observation_online,
        )
    results = []
    for index, sample in enumerate(samples, start=1):
        logger.info(
            "E3 sample %d/%d split=%s dialog_index=%s image_id=%s",
            index,
            len(samples),
            sample.get("split"),
            sample.get("dialog_index"),
            sample.get("image_id"),
        )
        try:
            if target_observer is not None:
                sample = dict(sample)
                sample["target_observation"] = target_observer.observe(sample)
            result = await evaluate_sample(
                service=service,
                user_simulator=user_simulator,
                gallery=gallery,
                sample=sample,
                methods=methods,
                turns=args.turns,
                ks=ks,
                search_depth=search_depth,
                evidence_top_k=args.evidence_top_k,
                oracle_overlap_threshold=args.oracle_overlap_threshold,
                fact_top_m=args.fact_top_m,
                fact_alpha=args.fact_alpha,
                fact_beta=args.fact_beta,
                fact_gamma=args.fact_gamma,
                fact_delta=args.fact_delta,
                save_evidence=args.save_evidence,
                selection_policy=args.selection_policy,
                stop_on_hit_k=args.stop_on_hit_k,
                initial_query_source=args.initial_query_source,
                retrieval_index=args.retrieval_index,
                fusion_alpha=args.fusion_alpha,
                fusion_pool_size=args.fusion_pool_size,
            )
        except Exception as exc:
            if not args.continue_on_error:
                raise
            logger.exception("Sample failed; recording error and continuing")
            result = {
                "query_id": sample.get("query_id"),
                "split": sample.get("split"),
                "dialog_index": sample.get("dialog_index"),
                "image_id": sample.get("image_id"),
                "image_path": sample.get("image_path"),
                "base_caption": sample.get("base_caption"),
                "methods": {},
                "error": "sample_failed",
                "error_type": type(exc).__name__,
            }

        results.append(result)
        write_sample_conversation_log(
            log_dir=args.conversation_log_dir,
            result=result,
            sample_index=index,
        )
        if args.output_jsonl:
            args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with args.output_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")

    payload = {
        "config": {
            "experiment": "E3",
            "scenario": str(args.scenario) if args.scenario else None,
            "scenario_name": scenario.get("scenario_name") if scenario else None,
            "dataset": args.dataset,
            "benchmark": benchmark_report,
            "embedding_mode": args.embedding_mode or args.split,
            "split": "benchmark_manifest" if benchmark is not None else args.split,
            "limit": args.limit,
            "offset": args.offset,
            "turns": args.turns,
            "methods": methods,
            "ks": ks,
            "search_depth": search_depth,
            "evidence_top_k": args.evidence_top_k,
            "oracle_overlap_threshold": args.oracle_overlap_threshold,
            "fact_selection": {
                "qvfs_top_m": args.fact_top_m,
                "alpha": args.fact_alpha,
                "beta": args.fact_beta,
                "gamma": args.fact_gamma,
                "delta": args.fact_delta,
            },
            "clip_model": args.clip_model,
            "siglip_model": args.siglip_model,
            "embedding_backend": args.embedding_backend,
            "embedding_model": embedding_model,
            "device": args.device,
            "llm_provider": args.llm_provider,
            "reasoning_model": args.reasoning_model,
            "local_llm_model": args.local_llm_model,
            "user_sim_provider": args.user_sim_provider,
            "user_sim_model": args.user_sim_model,
            "user_sim_vlm_model": args.user_sim_vlm_model,
            "target_observation_provider": args.target_observation_provider,
            "target_observation_model": (
                args.target_observation_model
                or (args.local_llm_model if args.target_observation_provider == "local" else args.reasoning_model)
            ),
            "gallery_overlap": overlap,
            "interaction_policy": args.selection_policy,
            "stop_on_hit_k": args.stop_on_hit_k,
            "initial_query_source": args.initial_query_source,
            "retrieval_index": args.retrieval_index,
            "fusion_alpha": args.fusion_alpha,
            "fusion_pool_size": None if benchmark is not None else args.fusion_pool_size,
            "conversation_log_dir": str(args.conversation_log_dir) if args.conversation_log_dir else None,
        },
        "summary": summarize_e3(results, methods, ks, args.turns, fixed_cohort=benchmark is not None),
        "results": results,
    }

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="E3 turn-by-turn RAIR evaluation over multiple interaction turns."
    )
    parser.add_argument("--scenario", type=Path, default=None)
    parser.add_argument("--dataset", choices=["visdial", "flickr30k"], default=None)
    parser.add_argument("--benchmark-track", choices=["visdial_interactive_primary", "flickr_interactive_secondary", "flickr_TIR_optional_control"])
    parser.add_argument("--benchmark-preflight-only", action="store_true",
                        help="Validate manifests, all gallery images, and DB embedding coverage without loading models.")
    parser.add_argument("--embedding-mode", choices=["train", "val", "test", "all"], default=None)
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--turns", type=int, default=None,
                        help="Refinement turns after t=0; default 10 for interactive benchmark tracks, otherwise 5.")
    parser.add_argument("--initial-query-source", choices=["auto", "base_caption", "vlm_user"], default="auto")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 5, 10, 20, 50])
    parser.add_argument("--search-depth", type=int, default=100)
    parser.add_argument("--retrieval-index", choices=["image", "caption", "fusion"], default="image")
    parser.add_argument("--fusion-alpha", type=float, default=None)
    parser.add_argument("--fusion-pool-size", type=int, default=200)
    parser.add_argument("--evidence-top-k", type=int, default=None)
    parser.add_argument("--oracle-overlap-threshold", type=int, default=2)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["rair_without_facts", "rair_full", "rair_full_qvfs", "rair_full_qafs"],
        default=["rair_full_qvfs"],
    )
    parser.add_argument("--fact-top-m", type=int, default=4)
    parser.add_argument("--fact-alpha", type=float, default=0.5)
    parser.add_argument("--fact-beta", type=float, default=0.3)
    parser.add_argument("--fact-gamma", type=float, default=0.2)
    parser.add_argument("--fact-delta", type=float, default=0.5)
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--siglip-model", default=os.environ.get("RAIR_SIGLIP_MODEL", "google/siglip-base-patch16-224"))
    parser.add_argument("--embedding-backend", choices=["clip", "siglip"], default=os.environ.get("RAIR_EMBEDDING_BACKEND", "clip"))
    parser.add_argument("--device", default=resolve_torch_device("CLIP_DEVICE"))
    parser.add_argument("--llm-provider", choices=["openai", "local"], default=os.environ.get("RAIR_LLM_PROVIDER", "local"))
    parser.add_argument("--reasoning-model", default=os.environ.get("RAIR_REASONING_MODEL", "gpt-4o"))
    parser.add_argument("--local-llm-model", default=os.environ.get("RAIR_LOCAL_LLM_MODEL", "google/gemma-3-12b-it"))
    parser.add_argument("--local-llm-device", default=resolve_torch_device("LOCAL_LLM_DEVICE"))
    parser.add_argument("--local-llm-dtype", default=os.environ.get("LOCAL_LLM_DTYPE", "bfloat16"))
    parser.add_argument("--local-llm-max-new-tokens", type=int, default=768)
    parser.add_argument("--local-llm-online", action="store_true")
    parser.add_argument(
        "--selection-policy",
        choices=["oracle_overlap", "llm_user_sim"],
        default="llm_user_sim",
        help="How E3 converts RAIR suggestions into the next user query.",
    )
    parser.add_argument(
        "--user-sim-model",
        default=None,
        help="Optional model override for the simulated user. Leave empty to reuse the active LLM model.",
    )
    parser.add_argument("--user-sim-provider", choices=["text", "vlm"], default="vlm")
    parser.add_argument("--user-sim-max-output-tokens", type=int, default=512)
    parser.add_argument("--user-sim-temperature", type=float, default=0.0)
    parser.add_argument("--user-sim-vlm-model", default=os.environ.get("RAIR_USER_SIM_VLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct"))
    parser.add_argument("--user-sim-vlm-device", default=os.environ.get("RAIR_USER_SIM_VLM_DEVICE", "cuda"))
    parser.add_argument("--user-sim-vlm-dtype", default=os.environ.get("RAIR_USER_SIM_VLM_DTYPE", "bfloat16"))
    parser.add_argument("--user-sim-vlm-online", action="store_true")
    parser.add_argument("--target-observation-provider", choices=["none", "openai", "local"], default="none")
    parser.add_argument("--target-observation-model", default=os.environ.get("RAIR_TARGET_OBSERVATION_MODEL"))
    parser.add_argument("--target-observation-image-root", default=os.environ.get("RAIR_IMAGE_ROOT"))
    parser.add_argument("--target-observation-max-output-tokens", type=int, default=512)
    parser.add_argument("--target-observation-device", default=os.environ.get("RAIR_TARGET_OBSERVATION_DEVICE", "cuda"))
    parser.add_argument("--target-observation-dtype", default=os.environ.get("RAIR_TARGET_OBSERVATION_DTYPE", "bfloat16"))
    parser.add_argument("--target-observation-online", action="store_true")
    parser.add_argument(
        "--stop-on-hit-k",
        type=int,
        default=10,
        help="Stop refining a sample once the target is already within top K, simulating user selection.",
    )
    parser.add_argument("--save-evidence", action="store_true")
    parser.add_argument(
        "--conversation-log-dir",
        type=Path,
        default=None,
        help="Optional directory for one JSON interaction log per target image.",
    )
    parser.add_argument("--output", type=Path, default=Path("e3_turn_by_turn_results.json"))
    parser.add_argument("--output-jsonl", type=Path, default=None)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args(argv)
    args.benchmark = None
    if args.benchmark_track:
        args.benchmark = load_track(args.benchmark_track)
        track = args.benchmark["track"]
        if args.dataset is not None and args.dataset != track["dataset"]:
            parser.error("--dataset does not match --benchmark-track")
        args.dataset = track["dataset"]
        if args.scenario:
            parser.error("--scenario cannot override a frozen benchmark query manifest")
        if args.initial_query_source not in {"auto", "base_caption"}:
            parser.error("Benchmark tracks require official-caption initialization, not vlm_user")
        args.initial_query_source = "base_caption"
        args.turns = track["max_refinement_turns"] if args.turns is None else args.turns
        if not 0 <= args.turns <= track["max_refinement_turns"]:
            parser.error("Turn budget exceeds the selected benchmark track")
        if args.llm_provider != "local" or args.target_observation_provider == "openai":
            parser.error("Benchmark tracks are local-only; OpenAI providers are disabled")
        if args.selection_policy != "llm_user_sim" or args.user_sim_provider != "vlm":
            parser.error("Benchmark tracks require image-grounded local VLM feedback, not an oracle/text simulator")
        if args.stop_on_hit_k != 10:
            parser.error("Benchmark tracks use the frozen stop-on-top-10 rule")
        if args.embedding_mode not in {None, "all"}:
            parser.error("Benchmark gallery membership follows the manifest, not a DB train/val/test filter")
        args.embedding_mode = "all"
        if not args.target_observation_image_root:
            parser.error("--target-observation-image-root is required for benchmark image coverage checks")
    elif args.benchmark_preflight_only:
        parser.error("--benchmark-preflight-only requires --benchmark-track")
    else:
        args.dataset = args.dataset or "visdial"
        args.turns = 5 if args.turns is None else args.turns
        args.limit = 20 if args.limit is None else args.limit
    args.evidence_top_k = (50 if args.benchmark else 10) if args.evidence_top_k is None else args.evidence_top_k
    args.fusion_alpha = (0.9 if args.benchmark else 0.7) if args.fusion_alpha is None else args.fusion_alpha
    if args.turns < 0 or args.offset < 0 or args.evidence_top_k < 1 or args.search_depth < 1 or any(k < 1 for k in args.k):
        parser.error("Turns/offset must be nonnegative; K and retrieval depths must be positive")
    if not 0 <= args.fusion_alpha <= 1:
        parser.error("--fusion-alpha must be in [0, 1]")
    return args


def main() -> None:
    args = parse_args()
    if args.limit is not None and args.limit < 0:
        args.limit = None

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
