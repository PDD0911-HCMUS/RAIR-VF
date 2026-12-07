"""Common fixed/adaptive evaluator. Private target labels never enter method requests."""

import hashlib
import json
import time

from Experiments.benchmark_protocol import image_key
from Experiments.comparison_protocol import fixed_feedback_context, summarize_fixed_rank_traces


def episode_key(query_id):
    return hashlib.sha256(query_id.encode()).hexdigest()


def validate_ranking(ranking, benchmark):
    if isinstance(ranking, list) and len(ranking) == len(benchmark["gallery_paths"]):
        if len(set(ranking)) == len(ranking) and set(ranking) == set(benchmark["gallery_paths"]):
            return list(ranking)
    expected = {image_key(path, benchmark["track"]["dataset"]): path for path in benchmark["gallery_paths"]}
    if not isinstance(ranking, list) or len(ranking) != len(expected):
        raise ValueError("A full-gallery ranking is required; top-K-only output is not an exact rank")
    keys = [image_key(path, benchmark["track"]["dataset"]) for path in ranking]
    if len(set(keys)) != len(keys) or set(keys) != set(expected):
        raise ValueError("Ranking has duplicates, missing images, or images outside the corpus")
    return [expected[key] for key in keys]


def fixed_request(sample, dialogue, turn):
    visible = fixed_feedback_context(dialogue, turn)
    return {"episode_id": episode_key(sample["query_id"]), "turn": turn,
            "initial_query": visible["initial_query"],
            "feedback": [item["text"] for item in visible["feedback_pairs"]],
            "conversation": [], "latest_feedback": visible["latest_user_message"]}


def evaluate(benchmark, backend, lane, dialogues=None, simulator=None, descriptions=None,
             max_turn=10, log_stream=None):
    if lane not in {"fixed", "adaptive", "tir"}:
        raise ValueError("Unknown comparison lane")
    if lane == "fixed" and dialogues is None:
        raise ValueError("Fixed-feedback lane requires a frozen dialogue condition")
    if lane == "adaptive" and (simulator is None or descriptions is None):
        raise ValueError("Adaptive lane requires a common simulator and user-display descriptions")
    if lane == "tir" and max_turn:
        raise ValueError("TIR has only turn zero")
    samples = benchmark["samples"]
    if not samples or len({row["query_id"] for row in samples}) != len(samples) or not 0 <= max_turn <= 10:
        raise ValueError("Expected a nonempty unique cohort and turn budget in [0, 10]")
    states = {episode_key(sample["query_id"]): {"sample": sample, "conversation": [], "feedback": [],
                                              "last_response": None, "stopped": False, "failed": False}
              for sample in samples}
    traces = {sample["query_id"]: [] for sample in samples}
    observed = {sample["query_id"]: [] for sample in samples}
    absorbed = {sample["query_id"]: [] for sample in samples}
    errors, retries, model_requests, simulated_turns = [], 0, 0, 0
    feedback_model_attempts, unknown_feedback_attempts = 0, 0
    timings = []
    for turn in range(max_turn + 1):
        turn_start = time.perf_counter()
        feedback_start = time.perf_counter()
        requests = []
        feedback_map = {}
        if lane == "adaptive" and turn:
            feedback_jobs = []
            for key, state in states.items():
                if state["stopped"] or state["failed"] or state["last_response"] is None:
                    continue
                response, sample = state["last_response"], state["sample"]
                feedback_jobs.append({"episode_id": key, "image_path": sample["image_path"],
                                      "initial_query": sample["base_caption"], "conversation": state["conversation"],
                                      "current_search_text": response["search_text"], "system_message": response["system_message"],
                                      "descriptions": [descriptions[path] for path in response["ranking"][:3]]})
            if feedback_jobs and hasattr(simulator, "respond_batch"):
                try:
                    feedback_map = simulator.respond_batch(feedback_jobs)
                except Exception as exc:
                    feedback_map = {job["episode_id"]: {"error": type(exc).__name__} for job in feedback_jobs}
        for key, state in states.items():
            sample = state["sample"]
            if state["stopped"]:
                traces[sample["query_id"]].append(traces[sample["query_id"]][-1])
                observed[sample["query_id"]].append(False)
                absorbed[sample["query_id"]].append(True)
                continue
            if state["failed"]:
                traces[sample["query_id"]].append(None)
                observed[sample["query_id"]].append(False)
                absorbed[sample["query_id"]].append(False)
                continue
            try:
                if lane == "fixed":
                    request = fixed_request(sample, dialogues[sample["query_id"]], turn)
                else:
                    if turn:
                        response = state["last_response"]
                        if response is None:
                            raise ValueError("Cannot simulate feedback without an observed system response")
                        displayed = [descriptions[path] for path in response["ranking"][:3]]
                        if hasattr(simulator, "respond_batch"):
                            feedback = feedback_map[key]
                            feedback_model_attempts += feedback.get("attempts", 0)
                            unknown_feedback_attempts += "attempts" not in feedback
                            if "error" in feedback:
                                raise ValueError("Feedback worker failed after the permitted retry")
                        else:
                            for attempt in range(2):
                                try:
                                    feedback_model_attempts += 1
                                    feedback = simulator.respond(sample["image_path"], sample["base_caption"], state["conversation"],
                                                                 response["search_text"], response["system_message"], displayed)
                                    break
                                except Exception:
                                    if attempt:
                                        raise
                                    retries += 1
                        state["feedback"].append(feedback["feedback"])
                        state["last_feedback"] = feedback
                        state["conversation"].append({"role": "user", "content": feedback["feedback"]})
                        simulated_turns += 1
                    request = {"episode_id": key, "turn": turn, "initial_query": sample["base_caption"],
                               "feedback": list(state["feedback"]), "conversation": list(state["conversation"]),
                               "latest_feedback": state["feedback"][-1] if state["feedback"] else sample["base_caption"]}
                requests.append(request)
            except Exception as exc:
                errors.append({"query_id": sample["query_id"], "turn": turn, "stage": "feedback", "error": type(exc).__name__})
                traces[sample["query_id"]].append(None)
                observed[sample["query_id"]].append(False)
                absorbed[sample["query_id"]].append(False)
                state["failed"] = True
        if not requests:
            continue
        feedback_seconds = time.perf_counter() - feedback_start
        responses = None
        start = time.perf_counter()
        for attempt in range(2):
            try:
                responses = backend.rank_batch(requests)
                if len(responses) != len(requests) or {item["episode_id"] for item in responses} != {item["episode_id"] for item in requests}:
                    raise ValueError("Backend response cohort mismatch")
                break
            except Exception as exc:
                responses = None
                if not attempt:
                    retries += 1
                    continue
                errors.append({"turn": turn, "stage": "rank_batch", "error": type(exc).__name__, "affected_episodes": len(requests)})
        model_requests += len(requests)
        response_map = {item["episode_id"]: item for item in responses} if responses is not None else {}
        for request in requests:
            state = states[request["episode_id"]]
            sample = state["sample"]
            try:
                response = response_map[request["episode_id"]]
                ranking = validate_ranking(response["ranking"], benchmark)
                response = {**response, "ranking": ranking}
                rank = ranking.index(sample["image_path"]) + 1
                state["last_response"] = response
                if not state["conversation"]:
                    state["conversation"].append({"role": "user", "content": sample["base_caption"]})
                state["conversation"].append({"role": "assistant", "content": response["system_message"]})
                state["stopped"] = lane == "adaptive" and rank <= 10
                record = {"query_id": sample["query_id"], "image_path": sample["image_path"], "turn": turn,
                          "rank": rank, "search_text": response["search_text"], "system_message": response["system_message"],
                          "feedback": request["latest_feedback"], "top_results": ranking[:100],
                          "user_feedback": state.get("last_feedback"),
                          "ranking_sha256": hashlib.sha256(json.dumps(ranking, separators=(",", ":")).encode()).hexdigest(),
                          "telemetry": response.get("telemetry", {}), "observed": True}
            except Exception as exc:
                rank = None
                record = {"query_id": sample["query_id"], "turn": turn, "rank": None,
                          "error": type(exc).__name__, "observed": False}
                errors.append(record)
                state["failed"] = True
            traces[sample["query_id"]].append(rank)
            observed[sample["query_id"]].append(rank is not None)
            absorbed[sample["query_id"]].append(False)
            if log_stream is not None:
                log_stream.write(json.dumps(record, ensure_ascii=True) + "\n")
                log_stream.flush()
        timings.append({"turn": turn, "episodes_attempted": len(requests),
                        "feedback_wall_seconds": feedback_seconds,
                        "method_and_rank_evaluation_wall_seconds": time.perf_counter()-start,
                        "total_turn_wall_seconds": time.perf_counter()-turn_start})
        print(f"Comparison turn {turn}: {len(requests)} observed attempts, batch {time.perf_counter()-start:.2f}s", flush=True)
    summary = summarize_fixed_rank_traces([sample["query_id"] for sample in samples], traces,
                                         len(benchmark["gallery_paths"]), max_turn=max_turn)
    for turn, values in summary["turns"].items():
        index = int(turn)
        values["available_rank_values"] = values["observed_ranks"]
        values["observed_ranks"] = sum(mask[index] for mask in observed.values())
        values["absorbing_states"] = sum(mask[index] for mask in absorbed.values())
        for k in (1, 10, 20, 50):
            values[f"cumulative_success@{k}_from_t0"] = sum(
                any(rank is not None and rank <= k for rank in row[:index+1]) for row in traces.values()) / len(traces)
            values[f"cumulative_success@{k}_from_t1"] = (sum(
                any(rank is not None and rank <= k for rank in row[1:index+1]) for row in traces.values()) / len(traces)) if index else None
    return {"schema": "rair_controlled_comparison_v1", "lane": lane, "ranks": traces, "summary": summary,
            "errors": errors, "batch_retries": retries, "ranking_requests": model_requests,
            "successful_user_feedback_turns": simulated_turns,
            "known_user_model_attempts": feedback_model_attempts,
            "feedback_jobs_with_unknown_attempt_count": unknown_feedback_attempts,
            "turn_timings": timings,
            "post_stop_policy": "absorbing_not_a_new_observation" if lane == "adaptive" else "no_early_stop",
            "published_protocol_equivalence_claimed": False}
