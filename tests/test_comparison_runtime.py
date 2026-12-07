import ast
import contextlib
from copy import deepcopy
from datetime import datetime
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from Experiments.baseline_adapters import NativeRankExtension, StableStage3Order, chatir_dialogue, native_module
from Experiments.baseline_sources import source_tree
from Experiments.benchmark_protocol import canonical_hash
from Experiments.comparison_engine import episode_key, evaluate, fixed_request, validate_ranking
from Experiments.run_comparison import REVIEW_CHECKS, pilot_review_valid, resolved_config
from scripts.generate_benchmark_metadata import metadata_record


class ComparisonRuntimeTests(unittest.TestCase):
    def benchmark(self):
        return {"track": {"dataset": "visdial"}, "gallery_paths": [f"{i}.jpg" for i in range(1, 13)],
                "samples": [{"query_id": "private-target-12", "image_id": "12", "image_path": "12.jpg", "base_caption": "official caption"}]}

    def dialogue(self):
        return {"query_id": "private-target-12", "initial_caption": "official caption",
                "feedback_turns": [{"turn": turn, "text": f"feedback {turn} FUTURE_{turn}"} for turn in range(1, 11)]}

    def backend(self, benchmark, ranks):
        def rank_batch(requests):
            responses = []
            for request in requests:
                ranking = list(benchmark["gallery_paths"])
                ranking.remove("12.jpg")
                ranking.insert(ranks[request["turn"]] - 1, "12.jpg")
                responses.append({"episode_id": request["episode_id"], "ranking": ranking,
                                  "search_text": "query", "system_message": "system response"})
            return responses
        return Mock(rank_batch=Mock(side_effect=rank_batch))

    def run_fixed(self, backend, turns=3):
        benchmark = self.benchmark()
        with contextlib.redirect_stdout(io.StringIO()):
            return evaluate(benchmark, backend, "fixed", {"private-target-12": self.dialogue()}, max_turn=turns)

    def test_fixed_prefix_hides_future_and_private_target_identity(self):
        request = fixed_request(self.benchmark()["samples"][0], self.dialogue(), 1)
        rendered = json.dumps(request)
        self.assertIn("FUTURE_1", rendered)
        self.assertNotIn("FUTURE_2", rendered)
        self.assertNotIn("12.jpg", rendered)
        self.assertNotIn("private-target-12", rendered)
        self.assertEqual(request["episode_id"], episode_key("private-target-12"))

    def test_fixed_feedback_never_stops_and_pointwise_can_decrease(self):
        backend = self.backend(self.benchmark(), [1, 12, 2, 12])
        result = self.run_fixed(backend)
        self.assertEqual(backend.rank_batch.call_count, 4)
        turns = result["summary"]["turns"]
        self.assertEqual(turns["1"]["pointwise_hit@10"], 0)
        self.assertEqual(turns["1"]["cumulative_success@10_from_t0"], 1)
        self.assertEqual(turns["1"]["cumulative_success@10_from_t1"], 0)

    def test_adaptive_stops_and_does_not_count_absorption_as_observed(self):
        benchmark = self.benchmark()
        backend = self.backend(benchmark, [12, 1])
        class User:
            respond = Mock(return_value={"feedback": "red shirt", "intent": "add"})
        user = User()
        with contextlib.redirect_stdout(io.StringIO()):
            result = evaluate(benchmark, backend, "adaptive", simulator=user,
                              descriptions={path: f"description {path}" for path in benchmark["gallery_paths"]}, max_turn=5)
        self.assertEqual(backend.rank_batch.call_count, 2)
        self.assertEqual(user.respond.call_count, 1)
        self.assertEqual(result["ranks"]["private-target-12"], [12, 1, 1, 1, 1, 1])
        final = result["summary"]["turns"]["5"]
        self.assertEqual(final["observed_ranks"], 0)
        self.assertEqual(final["absorbing_states"], 1)
        self.assertEqual(final["mrr"], 1)

    def test_partial_failure_retains_prior_trace_and_all_denominators(self):
        backend = self.backend(self.benchmark(), [12, 2])
        first = backend.rank_batch.side_effect
        def fail_after_first(requests):
            if requests[0]["turn"]:
                raise RuntimeError("failure")
            return first(requests)
        backend.rank_batch.side_effect = fail_after_first
        result = self.run_fixed(backend)
        self.assertEqual(result["ranks"]["private-target-12"], [12, None, None, None])
        self.assertEqual(backend.rank_batch.call_count, 3)
        self.assertEqual(result["summary"]["turns"]["3"]["num_episodes"], 1)
        self.assertEqual(result["summary"]["turns"]["0"]["mrr"], 1/12)
        self.assertEqual(result["summary"]["incomplete_episodes"], 1)

    def test_invalid_response_cohort_cannot_leave_a_successful_stale_response(self):
        backend = Mock()
        backend.rank_batch.return_value = [{"episode_id": "wrong episode", "ranking": ["12.jpg"]}]
        result = self.run_fixed(backend)
        self.assertEqual(result["ranks"]["private-target-12"], [None]*4)
        self.assertEqual(backend.rank_batch.call_count, 2)

    def test_ranking_is_a_permutation_not_a_censored_top_k(self):
        benchmark = self.benchmark()
        for ranking in [["12.jpg"], ["1.jpg"]*12, [*benchmark["gallery_paths"][:-1], "999.jpg"]]:
            with self.subTest(ranking=ranking), self.assertRaises(ValueError):
                validate_ranking(ranking, benchmark)
        aliases = [f"unlabeled2017/{i:012d}.jpg" for i in range(1,13)]
        self.assertEqual(validate_ranking(aliases, benchmark), benchmark["gallery_paths"])

    def test_adaptive_feedback_worker_errors_are_not_dropped(self):
        benchmark = self.benchmark()
        user = Mock(respond_batch=Mock(side_effect=RuntimeError("worker unavailable")))
        with contextlib.redirect_stdout(io.StringIO()):
            result = evaluate(benchmark, self.backend(benchmark, [12]), "adaptive", simulator=user,
                              descriptions={path: "shared description" for path in benchmark["gallery_paths"]}, max_turn=3)
        self.assertEqual(result["ranks"]["private-target-12"], [12, None, None, None])
        self.assertEqual(result["summary"]["cohort_size"], 1)

    def test_native_chatir_uses_question_answer_pairs_without_future_turns(self):
        request = {"initial_query": "caption", "feedback": ["answer"], "conversation": [
            {"role": "user", "content": "caption"}, {"role": "assistant", "content": "What color?"},
            {"role": "user", "content": "red"}]}
        self.assertEqual(chatir_dialogue(request), ["caption", "What color? red"])
        request["conversation"] = []
        self.assertEqual(chatir_dialogue(request), ["caption", "answer"])

    def test_rank_extension_only_changes_native_retrieval_output_cap(self):
        source = "def stage1_retrieve(values):\n    return values[:15000]\ndef other(values):\n    return values[:15000]\n"
        extension = NativeRankExtension()
        tree = extension.visit(ast.parse(source))
        self.assertEqual(extension.changes, 1)
        namespace = {}
        exec(compile(ast.fix_missing_locations(tree), "test", "exec"), namespace)
        values = list(range(16000))
        self.assertEqual(len(namespace["stage1_retrieve"](values)), 16000)
        self.assertEqual(len(namespace["other"](values)), 15000)

    def test_native_parameterization_fails_when_pinned_factory_shape_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/"factory.py"
            source.write_text("def factory():\n    return 'weights'\n")
            module = native_module(source, "fixture", {"weights": "absolute/weights"})
            self.assertEqual(module.factory(), "absolute/weights")
            with self.assertRaises(ValueError):
                native_module(source, "fixture", {"missing constant": "value"})

    def test_stage_three_extension_preserves_original_candidate_indices(self):
        source = ("def stage3_evaluate(sorted_names, evaluated_correct_idx):\n"
                  "    evaluated_sorted_names = []\n"
                  "    for correct_idx in evaluated_correct_idx:\n"
                  "        evaluated_sorted_names.append(sorted_names.pop(correct_idx))\n"
                  "    return evaluated_sorted_names + sorted_names\n")
        extension = StableStage3Order()
        tree = extension.visit(ast.parse(source))
        self.assertEqual(extension.changes, 1)
        namespace = {}
        exec(compile(ast.fix_missing_locations(tree), "test", "exec"), namespace)
        self.assertEqual(namespace["stage3_evaluate"](["a", "b", "c", "d"], [0, 1]), ["a", "b", "c", "d"])
        self.assertEqual(namespace["stage3_evaluate"](["a", "b", "c", "d"], [1, 2]), ["b", "c", "a", "d"])

    def test_pilot_review_requires_exact_checks_and_current_binding(self):
        binding = {"images": "hash", "metadata": "hash"}
        checks = {key: True for key in REVIEW_CHECKS}
        self.assertTrue(pilot_review_valid({"binding": binding, "checks": checks}, binding))
        for invalid in ({"looks_good": True}, {**checks, "interface_neutrality_checked": False}, {}):
            self.assertFalse(pilot_review_valid({"binding": binding, "checks": invalid}, binding))
        self.assertFalse(pilot_review_valid({"binding": {"images": "changed"}, "checks": checks}, binding))

    def test_pinned_native_stage_three_with_multiple_yes_outputs(self):
        path = Path(__file__).resolve().parents[1]/"external/ImageScope/imagescope.py"
        if not path.exists():
            self.skipTest("Pinned optional upstream sources not fetched")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "stage3_evaluate")
        extension = StableStage3Order()
        method = extension.visit(method)
        self.assertEqual(extension.changes, 1)
        namespace = {"deepcopy": deepcopy, "datetime": datetime, "tqdm": lambda values, **kwargs: values}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), str(path), "exec"), namespace)
        engine = SimpleNamespace(states={0: {"info": {"tgt_img": "dummy"}, "result": {
            "s2_rerank": {"sorted_names": ["a", "b", "c", "dummy"]},
            "stage3_eval": {"outputs": [{"decision": True}, {"decision": True}, {"decision": False}]}}}},
            args=SimpleNamespace(alpha=3, split="valid", dataset="VisDial"),
            calculate_recall=lambda ranks: {}, save_states=Mock(), logger=Mock())
        namespace["stage3_evaluate"](engine)
        self.assertEqual(engine.states[0]["result"]["stage3_eval"]["sorted_names"], ["a", "b", "c", "dummy"])
        engine.save_states.assert_called_once()

    def test_source_fingerprint_uses_platform_independent_order_and_line_endings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"a.py").write_bytes(b"print('a')\r\n")
            (root/"B.py").write_bytes(b"print('B')\r\n")
            first = source_tree(root)
            self.assertEqual([item["path"] for item in first], ["B.py", "a.py"])
            (root/"a.py").write_bytes(b"print('a')\n")
            self.assertEqual(source_tree(root), first)

    def test_same_shared_metadata_path_is_resolved_consistently(self):
        config = resolved_config({"shared_metadata": "artifacts/facts.jsonl", "rair": {"metadata": "artifacts/facts.jsonl"}})
        self.assertEqual(config["shared_metadata"], config["rair"]["metadata"])

    def test_image_only_metadata_record_rejects_target_annotations(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"1.jpg").write_bytes(b"image bytes for hashing")
            generated = {"description": "A person on a bicycle", "visual_facts": ["a bicycle"]}
            record = metadata_record("1.jpg", "visdial", root, generated, "test/model", "a"*40, {"do_sample": False})
            self.assertEqual(record["provenance"]["input_fields"], ["image_pixels"])
            self.assertEqual(set(record), {"image_id", "image_path", "description", "visual_facts", "provenance"})
            with self.assertRaises(ValueError):
                metadata_record("1.jpg", "visdial", root, {**generated, "target_facts": ["hidden"]},
                                "test/model", "a"*40, {"do_sample": False})


if __name__ == "__main__":
    unittest.main()
