"""Method-neutral, image-grounded feedback for controlled comparison runs."""

import json
import time


USER_PROMPT = (
    "You are a user trying to find a target image. Inspect the separately provided target image, "
    "your visible conversation, the current search text, the displayed candidate descriptions, "
    "and the latest system message. Respond naturally to the system's question or proposals. "
    "You may answer, accept a matching detail, correct a mismatch, exclude an incorrect detail, "
    "or keep the query unchanged. Give at most one new or corrected visible detail in one short "
    "sentence. Do not invent details, infer retrieval rank, or optimize benchmark scores. "
    'Return JSON only: {"feedback":"...","intent":"answer|add|correct|exclude|reject|no_change"}.'
)
INTENTS = {"answer", "add", "correct", "exclude", "reject", "no_change"}


def visible_user_context(initial_query, conversation, current_search_text, system_message, descriptions):
    messages = []
    for item in conversation:
        if item.get("role") not in {"user", "assistant"} or not isinstance(item.get("content"), str):
            raise ValueError("Expected visible user/assistant messages")
        messages.append({"role": item["role"], "content": item["content"]})
    if any(not isinstance(description, str) or not description.strip() for description in descriptions[:3]):
        raise ValueError("User-display descriptions must be nonempty strings")
    return {"initial_query": initial_query, "conversation": messages,
            "current_search_text": current_search_text, "system_message": system_message,
            "candidate_descriptions": list(descriptions[:3])}


class CommonUserSimulationService:
    def __init__(self, target_vlm):
        if target_vlm.provider not in {"local", "local_vlm"}:
            raise ValueError("Controlled user simulation requires a local image model")
        if target_vlm.max_output_tokens != 128:
            raise ValueError("Controlled user feedback has a fixed 128-token ceiling")
        self.target_vlm = target_vlm

    def respond(self, image_path, initial_query, conversation, current_search_text, system_message, descriptions):
        context = visible_user_context(initial_query, conversation, current_search_text, system_message, descriptions)
        prompt = USER_PROMPT + "\nVisible context:" + json.dumps(context, ensure_ascii=True, separators=(",", ":"))
        start = time.perf_counter()
        raw = self.target_vlm.generate_with_image({"image_path": image_path}, prompt)
        from Services.UserSimulationService import UserSimulationService

        data = UserSimulationService._safe_json_loads(raw)
        if not isinstance(data, dict) or set(data) != {"feedback", "intent"}:
            raise ValueError("Common user must return only feedback and intent")
        if data["intent"] not in INTENTS or not isinstance(data["feedback"], str) or not data["feedback"].strip():
            raise ValueError("Invalid common user feedback")
        return {"feedback": data["feedback"].strip(), "intent": data["intent"],
                "latency_ms": int((time.perf_counter() - start) * 1000),
                "generation": dict(getattr(self.target_vlm, "last_generation", {}))}
