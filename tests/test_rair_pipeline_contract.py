import asyncio
import json
import math
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from Experiments import e3_turn_by_turn as e3
from Services.CommonUserSimulationService import CommonUserSimulationService, visible_user_context
from Services.QVFSService import QVFS
from Services.RAIRInteractiveRetrievalService import RAIRInteractiveRetrievalService
from Services.VLMUserSimulationService import VLMUserSimulationService
from Services.VisDialGPTCLIPService import VisDialGPTCLIPService


class RAIRPipelineContractTests(unittest.TestCase):
    def test_common_user_prompt_and_native_commits_match_frozen_protocol(self):
        from Experiments.baseline_sources import SOURCES
        from Experiments.benchmark_protocol import PROTOCOL_PATH
        from Services.CommonUserSimulationService import USER_PROMPT

        protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
        self.assertEqual(protocol["comparison_design"]["comparison_lanes"]["controlled_adaptive"]["common_user_prompt"], USER_PROMPT)
        self.assertEqual(protocol["comparison_design"]["native_commits"], {key: value["commit"] for key, value in SOURCES.items()})

    def test_paper_log_inverse_frequency_and_versioned_legacy(self):
        modern = QVFS(None)
        legacy = QVFS(None, discriminative_version="linear_v1")
        key = modern.normalized_fact_key("red shirt")
        self.assertAlmostEqual(modern.discriminativeness_score("red shirt", {key: 25}, 50), math.log(2) / math.log(50))
        self.assertAlmostEqual(legacy.discriminativeness_score("red shirt", {key: 25}, 50), 1 - 24 / 49)
        self.assertEqual(modern.discriminativeness_score("red shirt", {key: 1}, 50), 1)
        self.assertEqual(modern.discriminativeness_score("red shirt", {key: 50}, 50), 0)
        self.assertEqual(modern.discriminativeness_score("red shirt", {key: 1}, 1), 0)

    def test_scoped_negation_and_attribute_regressions(self):
        qvfs = QVFS(None)
        cases = [
            ("a woman feeding a bird", "no other people", 0),
            ("other people are visible", "no other people", 1),
            ("a person without a hat", "a person without a hat", 0),
            ("a person wearing a hat", "a person without a hat", 1),
            ("a person not sitting", "a person standing", 0),
            ("a black shirt", "white pants", 0),
            ("a black shirt", "a white shirt", 1),
            ("a black and white shirt", "a white shirt", 0),
            ("a person sitting", "a person standing", 1),
            ("a person sitting", "a dog standing", 0),
            ("indoors", "outdoor", 1),
        ]
        for query, fact, expected in cases:
            with self.subTest(query=query, fact=fact):
                self.assertEqual(qvfs.contradiction_penalty(query, fact), expected)

    def test_actual_selection_uses_full_text_not_lossy_negation_tokens(self):
        embeddings = Mock()
        embeddings.embed_texts.return_value = np.array([[1., 0.], [1., 0.]])
        result = QVFS(embeddings).select("other people are visible", [{"visual_facts": ["no other people"]}])
        self.assertEqual(result[0]["qvfs"]["selected"][0]["components"]["contradiction"], 1)
        self.assertEqual(result[0]["qvfs"]["contradiction_version"], "scoped_v2")

    def test_all_facts_and_fifty_candidates_reach_reasoning_once_each(self):
        candidates = [{"rank": index + 1, "caption": "description",
                       "visual_facts": [f"fact {fact}" for fact in range(12)],
                       "positive_facts": ["fact 0"], "negative_facts": ["fact 1"],
                       "image_id": "PRIVATE_ID", "qvfs": {"score": 1}}
                      for index in range(50)]
        evidence = VisDialGPTCLIPService._compact_candidate_evidence_for_prompt(candidates)
        self.assertEqual(len(evidence), 50)
        self.assertTrue(all(len(candidate["visual_facts"]) == 12 for candidate in evidence))
        self.assertNotIn("PRIVATE_ID", json.dumps(evidence))
        self.assertTrue(all(set(candidate) == {"rank", "caption", "visual_facts"} for candidate in evidence))

    def test_accept_only_feedback_is_applied_and_prior_memory_is_not_forgotten(self):
        state = e3.initialize_interaction_state("a person riding a bicycle")
        state["positive_constraints"].append("a red shirt")
        updated = e3.update_interaction_state(state, {"action": "accept", "selected_suggestions": ["a paved road"],
                                                     "kept_constraints": ["a person riding a bicycle"]}, "query")
        self.assertIn("a paved road", updated["positive_constraints"])
        self.assertIn("a red shirt", updated["positive_constraints"])
        edited = e3.update_interaction_state(state, {"action": "edit", "selected_suggestions": ["wrong detail"],
                                                    "added_constraints": ["correct detail"]}, "query")
        self.assertNotIn("wrong detail", edited["positive_constraints"])

    def test_unchanged_rewrite_does_not_roll_back_new_memory(self):
        gallery = {"image_id": [f"{i}.jpg" for i in range(1, 13)], "caption": ["description"] * 12,
                   "img_em": np.array([[1, 0]] * 12), "cap_em": np.array([[1, 0]] * 12),
                   "benchmark_dataset": "flickr30k", "benchmark_target_positions": {str(i): i - 1 for i in range(1, 13)}}
        service = Mock()
        service.embed_texts.return_value = [[1, 0]]
        service.reasoning = AsyncMock(return_value={"suggestions": []})
        service.compose_query_from_state = AsyncMock(return_value=("person", 1))
        simulator = Mock()
        simulator.simulate_turn = AsyncMock(return_value=({"action": "accept", "selected_suggestions": ["red shirt"]}, 1))
        with patch.object(e3, "build_evidence", return_value=[]):
            asyncio.run(e3.run_method_turns(service, simulator, gallery, {"image_path": "12.jpg"}, "rair_full_qvfs",
                                            "person", 2, [10], 100, 50, 2, 4, .5, .3, .2, .5, True,
                                            "llm_user_sim", None, "fusion", .9, 200))
        second_state = simulator.simulate_turn.await_args_list[1].kwargs["interaction_state"]
        self.assertIn("red shirt", second_state["positive_constraints"])

    def test_vlm_context_never_includes_target_ids_paths_or_hidden_annotations(self):
        simulator = VLMUserSimulationService(Mock())
        context = simulator._build_vlm_context({"image_id": "PRIVATE_ID", "image_path": "PRIVATE_PATH",
                                                "positive_facts": ["HIDDEN_FACT"]}, "query", [], [], 1)
        rendered = json.dumps(context)
        for secret in ("PRIVATE_ID", "PRIVATE_PATH", "HIDDEN_FACT"):
            self.assertNotIn(secret, rendered)

    def test_common_user_receives_visible_text_only_and_no_qvfs_fields(self):
        context = visible_user_context("caption", [{"role": "user", "content": "caption", "rank": 999}],
                                       "query", "system message", ["first", "second", "third", "fourth"])
        self.assertEqual(context["candidate_descriptions"], ["first", "second", "third"])
        self.assertNotIn("rank", json.dumps(context))
        backend = Mock(provider="local", max_output_tokens=128, last_generation={})
        backend.generate_with_image.return_value = '{"feedback":"A red shirt.","intent":"add"}'
        simulator = CommonUserSimulationService(backend)
        response = simulator.respond("PRIVATE_IMAGE_PATH", "caption", [], "query", "system", ["description"])
        self.assertEqual(response["intent"], "add")
        args = backend.generate_with_image.call_args.args
        self.assertNotIn("PRIVATE_IMAGE_PATH", args[1])
        self.assertEqual(args[0], {"image_path": "PRIVATE_IMAGE_PATH"})

    def test_api_retains_feedback_without_suggestions_and_rolls_back_failed_turns(self):
        async def exercise():
            api = RAIRInteractiveRetrievalService()
            retrieval = Mock()
            retrieval.rewrite_query = AsyncMock(return_value=("a person", 1))
            retrieval.faiss_search.return_value = (["1.jpg"], ["description"], [0.5])
            retrieval.build_candidate_evidence.return_value = []
            retrieval.select_candidate_facts.return_value = []
            retrieval.reasoning = AsyncMock(return_value={"suggestions": []})
            with patch.object(api, "_get_retrieval_service", return_value=retrieval), patch.object(api, "get_gallery", return_value={}):
                first = await api.start_session("a person")
                session_id = first["session_id"]
                await api.submit_feedback(session_id, "a red shirt")
                await api.submit_feedback(session_id, "a paved road")
                before = api.get_session(session_id)
                self.assertEqual([pair["answer"] for pair in before["feedback_pairs"]], ["a red shirt", "a paved road"])
                self.assertEqual(len(retrieval.reasoning.await_args.kwargs["context_state"]["feedback_pairs"]), 2)
                retrieval.rewrite_query.side_effect = RuntimeError("model failed")
                with self.assertRaises(RuntimeError):
                    await api.submit_feedback(session_id, "uncommitted feedback")
                self.assertEqual(api.get_session(session_id), before)
        asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
