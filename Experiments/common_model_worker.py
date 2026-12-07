"""Explicit local-model worker, launched only by an executing comparison run."""

import argparse
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

QUESTION_PROMPT = (
    "Ask a new question in the following dialog, assume that the questions are designed to help us "
    "retrieve this image from a large collection of images:\n"
    "Caption: 2 full grown zebras standing by a brick building with a steel door\n"
    "Question: is this picture in color?\nAnswer: yes\nQuestion: do you see people?\n"
    "Answer: no\nQuestion: are the animals in a pen?\n\n"
)


def question_prompt(request):
    dialogue = f"Caption: {request['initial_query']}\n"
    for event in request["conversation"][1:]:
        label = "Question" if event["role"] == "assistant" else "Answer"
        dialogue += f"{label}: {event['content']}\n"
    return QUESTION_PROMPT + dialogue + 'Question:\nReturn JSON only: {"question":"one short follow-up question"}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["feedback", "question"], required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--image-root", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not re.fullmatch(r"[0-9a-f]{40}", config["revision"]):
        parser.error("A frozen local-model revision is required")
    requests = json.loads(args.requests.read_text(encoding="utf-8"))
    from Services.UserSimulationService import UserSimulationService

    if args.task == "feedback":
        from Services.CommonUserSimulationService import CommonUserSimulationService
        from Services.TargetObservationService import TargetObservationService

        if args.image_root is None:
            parser.error("Feedback worker requires the private target image root")
        backend = TargetObservationService(provider="local", model_name=config["model"], revision=config["revision"],
                                           max_output_tokens=128, image_root=str(args.image_root), dtype="bfloat16",
                                           device="cuda", local_files_only=True)
        user = CommonUserSimulationService(backend)
    else:
        from Services.LocalLLMService import LocalLLMService

        model = LocalLLMService(model_name=config["model"], revision=config["revision"], dtype="bfloat16",
                                device="cuda", local_files_only=True, context_window=config["context_window"])
    responses = {}
    for index, request in enumerate(requests, 1):
        for attempt in range(2):
            try:
                if args.task == "feedback":
                    value = user.respond(request["image_path"], request["initial_query"], request["conversation"],
                                         request["current_search_text"], request["system_message"], request["descriptions"])
                else:
                    raw = model.generate_answer(question_prompt(request), max_output_tokens=128, temperature=0)
                    value = UserSimulationService._safe_json_loads(raw)
                    if not isinstance(value, dict) or set(value) != {"question"} or not isinstance(value["question"], str) or not value["question"].strip():
                        raise ValueError("Questioner must return one question")
                    value["generation"] = dict(model.last_generation)
                responses[request["episode_id"]] = {**value, "attempts": attempt + 1}
                break
            except Exception as exc:
                if attempt:
                    responses[request["episode_id"]] = {"error": type(exc).__name__, "attempts": 2}
        print(f"{args.task} worker {index}/{len(requests)}", flush=True)
    args.responses.write_text(json.dumps(responses, ensure_ascii=True), encoding="utf-8")


if __name__ == "__main__":
    main()
