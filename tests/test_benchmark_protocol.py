import asyncio
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from Experiments.benchmark_protocol import (
    canonical_hash, exact_search, image_coverage, image_key, load_manifest,
    load_track, relative_image_path, restrict_gallery, select_gallery_positions,
)
from Experiments import e3_turn_by_turn as e3


class BenchmarkProtocolTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.paths = ["1.jpg", "2.jpg", "3.jpg"]
        self.queries = [
            {"query_id": "test:1:cap0", "image_id": "1", "image_path": "1.jpg", "initial_caption": "First official caption"},
            {"query_id": "test:1:cap1", "image_id": "1", "image_path": "1.jpg", "initial_caption": "Another official caption"},
            {"query_id": "test:3:cap0", "image_id": "3", "image_path": "3.jpg", "initial_caption": "Third official caption"},
        ]
        self.track = {
            "id": "visdial_interactive_primary", "dataset": "flickr30k",
            "query_manifest": "queries.json", "gallery_manifest": "gallery.json",
            "expected_query_episodes": 3, "expected_gallery_images": 3,
            "expected_distinct_target_images": 2, "max_refinement_turns": 10,
        }
        self.write_inputs()

    def write_inputs(self):
        for kind, records, filename, hash_key in [
            ("gallery", self.paths, "gallery.json", "gallery_records_sha256"),
            ("queries", self.queries, "queries.json", "query_records_sha256"),
        ]:
            digest = canonical_hash(records)
            payload = {"protocol_version": "v2", "dataset": "flickr30k", "kind": kind,
                       "records": records, "count": len(records), "records_sha256": digest}
            (self.root / filename).write_text(json.dumps(payload), encoding="utf-8")
            self.track[hash_key] = digest
        (self.root / "protocol.json").write_text(json.dumps({"protocol_id": "test-v2", "tracks": [self.track]}), encoding="utf-8")

    def load(self):
        return load_track(self.track["id"], self.root / "protocol.json", self.root)

    def gallery(self):
        return {"image_id": self.paths, "caption": ["one", "two", "three"],
                "img_em": np.array([[1, 0], [0.8, 0.6], [0, 1]], dtype=np.float32),
                "cap_em": np.array([[0, 1], [0.8, 0.6], [1, 0]], dtype=np.float32)}

    def parse(self, *extra):
        with patch.object(e3, "load_track", return_value=self.load()):
            return e3.parse_args(["--benchmark-track", self.track["id"],
                                  "--target-observation-image-root", str(self.root),
                                  "--llm-provider", "local", *extra])

    def test_captions_are_distinct_episodes_and_not_loaded_from_annotations(self):
        benchmark = self.load()
        self.assertEqual(len(benchmark["samples"]), 3)
        self.assertEqual(benchmark["samples"][1]["base_caption"], "Another official caption")
        self.assertNotIn("visual_facts", benchmark["samples"][0])
        self.assertFalse(benchmark["provenance"]["full_method_protocol_equivalence_claimed"])

    def test_modified_manifest_cannot_be_rehashed_to_evade_protocol_lock(self):
        path = self.root / "queries.json"
        payload = json.loads(path.read_text())
        payload["records"][0]["initial_caption"] = "Favorable replacement"
        payload["records_sha256"] = canonical_hash(payload["records"])
        path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.load()

    def test_manifest_kind_and_count_are_checked(self):
        for kind, count in [("gallery", 3), ("queries", 2)]:
            with self.subTest(kind=kind, count=count), self.assertRaises(ValueError):
                load_manifest(self.root / "queries.json", "flickr30k", kind, count, self.track["query_records_sha256"])

    def test_duplicate_query_ids_fail(self):
        self.queries[1]["query_id"] = self.queries[0]["query_id"]
        self.write_inputs()
        with self.assertRaisesRegex(ValueError, "duplicate query_id"):
            self.load()

    def test_target_membership_and_identity_are_checked(self):
        for image_path, image_id in [("4.jpg", "4"), ("1.jpg", "999")]:
            self.queries[0].update(image_path=image_path, image_id=image_id)
            self.write_inputs()
            with self.subTest(image_path=image_path), self.assertRaises(ValueError):
                self.load()

    def test_paths_cannot_escape_image_root(self):
        for path in ["../1.jpg", "/1.jpg", "F:/1.jpg", "folder/../../1.jpg", ""]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                relative_image_path(path)

    def test_gallery_coverage_includes_distractors(self):
        for name in ["1.jpg", "3.jpg"]:
            (self.root / name).touch()
        coverage = image_coverage(self.paths, self.root)
        self.assertFalse(coverage["complete"])
        self.assertEqual(coverage["missing_examples"], ["2.jpg"])

    def test_known_coco_aliases_match_without_arbitrary_digit_extraction(self):
        self.assertEqual(image_key("unlabeled2017/000000185565.jpg", "visdial"), "185565")
        self.assertEqual(image_key("VisualDialog_val2018_000000185565.jpg", "visdial"), "185565")
        self.assertNotEqual(image_key("other185565.jpg", "visdial"), "185565")

    def test_db_split_does_not_define_manifest_gallery_order_or_membership(self):
        positions = select_gallery_positions(["3.jpg", "999.jpg", "1.jpg", "2.jpg"], self.paths, "flickr30k")
        self.assertEqual(positions, [2, 3, 0])

    def test_missing_or_ambiguous_embedding_rows_fail_closed(self):
        for available in [["1.jpg", "3.jpg"], [*self.paths, "alias/1.jpg"]]:
            with self.subTest(available=available), self.assertRaises(ValueError):
                select_gallery_positions(available, self.paths, "flickr30k")

    def test_full_rank_is_not_censored_by_logged_top_k(self):
        gallery = restrict_gallery(self.gallery(), self.load())
        ids, _, _, rank = exact_search([[1, 0]], gallery, {"image_path": "3.jpg"}, 1, "image", 0.9)
        self.assertEqual(ids, ["1.jpg"])
        self.assertEqual(rank, 3)

    def test_exact_fusion_uses_raw_cosines_without_renormalizing_the_fused_vector(self):
        gallery = restrict_gallery(self.gallery(), self.load())
        ids, _, scores, rank = exact_search([[1, 0]], gallery, {"image_path": "3.jpg"}, 10, "fusion", 0.9)
        self.assertEqual(ids, ["1.jpg", "2.jpg", "3.jpg"])
        np.testing.assert_allclose(scores, [0.9, 0.8, 0.1], atol=1e-6)
        self.assertEqual(rank, 3)

    def test_ties_use_manifest_order(self):
        source = self.gallery()
        source["img_em"][:] = [1, 0]
        gallery = restrict_gallery(source, self.load())
        ids, _, _, rank = exact_search([[1, 0]], gallery, {"image_path": "3.jpg"}, 2, "image", 0.9)
        self.assertEqual(ids, ["1.jpg", "2.jpg"])
        self.assertEqual(rank, 3)

    def test_invalid_embeddings_fail(self):
        for bad in [[0, 0], [float("nan"), 1]]:
            source = self.gallery()
            source["cap_em"][0] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                restrict_gallery(source, self.load())

    def test_benchmark_defaults_do_not_inherit_the_old_twenty_sample_train_setup(self):
        args = self.parse()
        self.assertEqual(args.turns, 10)
        self.assertIsNone(args.limit)
        self.assertEqual(args.dataset, "flickr30k")
        self.assertEqual(args.embedding_mode, "all")
        self.assertEqual(args.initial_query_source, "base_caption")
        self.assertEqual(args.evidence_top_k, 50)
        self.assertEqual(args.fusion_alpha, 0.9)

    def test_legacy_defaults_are_preserved(self):
        args = e3.parse_args(["--llm-provider", "local"])
        self.assertEqual((args.dataset, args.turns, args.limit), ("visdial", 5, 20))
        self.assertEqual((args.evidence_top_k, args.fusion_alpha), (10, 0.7))

    def test_benchmark_rejects_api_oracle_and_incompatible_overrides(self):
        cases = [
            ["--llm-provider", "openai"], ["--target-observation-provider", "openai"],
            ["--selection-policy", "oracle_overlap"], ["--user-sim-provider", "text"],
            ["--initial-query-source", "vlm_user"], ["--embedding-mode", "train"],
            ["--dataset", "visdial"], ["--turns", "11"], ["--scenario", "scenario.json"],
        ]
        for extra in cases:
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse(*extra)

    def test_benchmark_samples_are_loaded_without_db_annotations(self):
        args = self.parse("--limit", "1", "--offset", "1")
        with patch.object(e3, "load_annotations", side_effect=AssertionError("No annotation lookup")):
            samples, scenario = e3.load_e3_samples(args)
        self.assertIsNone(scenario)
        self.assertEqual([s["query_id"] for s in samples], ["test:1:cap1"])

    def test_failures_remain_in_metric_denominators(self):
        records = [{"turn": 0, "rank": 20, "mrr": 0.05, "hit@10": 0},
                   {"turn": 1, "rank": 1, "mrr": 1.0, "hit@10": 1}]
        results = [{"methods": {"full": {"turns": records}}}, {"error": "failed", "methods": {}}]
        summary = e3.summarize_e3(results, ["full"], [10], 10, fixed_cohort=True)
        final = summary["methods"]["full"]["turns"]["10"]
        self.assertEqual(final["num_samples"], 2)
        self.assertEqual(final["failed_samples"], 1)
        self.assertEqual(final["mrr"], 0.5)
        self.assertEqual(final["cumulative_success@10"], 0.5)
        self.assertEqual(final["hit@10"], 0.5)

    def test_all_failed_cohort_still_has_zero_metrics(self):
        summary = e3.summarize_e3([{"error": "failed"}], ["full"], [10], 10, fixed_cohort=True)
        self.assertEqual(summary["methods"]["full"]["turns"]["10"]["mrr"], 0)

    def test_caption_queries_get_separate_logs_and_error_flags(self):
        for sample in self.load()["samples"][:2]:
            result = {**sample, "error": "sample_failed", "methods": {}}
            e3.write_sample_conversation_log(self.root / "logs", result, 1)
        logs = list((self.root / "logs").glob("*.json"))
        self.assertEqual(len(logs), 2)
        self.assertTrue(all(json.loads(p.read_text())["error"] == "sample_failed" for p in logs))

    def test_official_caption_does_not_call_vlm_initial_query_generation(self):
        service = Mock()
        service.rewrite_query = AsyncMock(return_value=("rewritten official caption", 1))
        simulator = Mock()
        simulator.generate_initial_query = AsyncMock(side_effect=AssertionError("Do not replace official q0"))
        sample = self.load()["samples"][0]
        with patch.object(e3, "run_method_turns", new_callable=AsyncMock, return_value={}):
            result = asyncio.run(e3.evaluate_sample(
                service, simulator, {}, sample, ["full"], 10, [10], 100, 50, 2, 4,
                0.5, 0.3, 0.2, 0.5, False, "llm_user_sim", 10, "base_caption", "fusion", 0.9, 200,
            ))
        self.assertEqual(result["raw_initial_query"], sample["base_caption"])
        simulator.generate_initial_query.assert_not_called()

    def test_image_failure_prevents_db_and_model_startup(self):
        args = self.parse("--benchmark-preflight-only")
        with patch("Services.VisDialGPTCLIPService.VisDialGPTCLIPService") as service:
            with self.assertRaisesRegex(ValueError, "Incomplete benchmark image coverage"):
                asyncio.run(e3.main_async(args))
            service.assert_not_called()

    def test_db_preflight_does_not_create_llm_clients(self):
        for path in self.paths:
            (self.root / path).touch()
        args = self.parse("--benchmark-preflight-only")
        with patch("Services.VisDialGPTCLIPService.VisDialGPTCLIPService") as service, \
                patch("Services.LocalLLMService.LocalLLMService") as local_llm, \
                patch("Services.OpenAIService.OpenAIService") as api_llm, contextlib.redirect_stdout(io.StringIO()):
            service.return_value.build_gallery.return_value = self.gallery()
            asyncio.run(e3.main_async(args))
            local_llm.assert_not_called()
            api_llm.assert_not_called()

    def run_mock_interaction(self, action):
        matrix = np.array([[1, 0]] * 11 + [[0, 1]], dtype=np.float32)
        gallery = {"image_id": [f"{i}.jpg" for i in range(1, 13)], "caption": ["description"] * 12,
                   "img_em": matrix, "cap_em": matrix, "benchmark_dataset": "flickr30k",
                   "benchmark_target_positions": {str(i): i - 1 for i in range(1, 13)}}
        service = Mock()
        service.embed_texts.side_effect = lambda query: [[0, 1]] if query == "refined" else [[1, 0]]
        service.reasoning = AsyncMock(return_value={"suggestions": [{"sug": "blue shirt", "type": "add_detail"}]})
        service.compose_query_from_state = AsyncMock(return_value=("refined", 2))
        simulator = Mock()
        simulator.simulate_turn = AsyncMock(return_value=({"action": action, "added_constraints": ["blue shirt"]}, 1))
        with patch.object(e3, "build_evidence", return_value=[]):
            result = asyncio.run(e3.run_method_turns(
                service, simulator, gallery, {"image_path": "12.jpg"}, "rair_full_qvfs", "person", 10,
                [10, 20, 50], 100, 50, 2, 4, 0.5, 0.3, 0.2, 0.5, False,
                "llm_user_sim", 10, "fusion", 0.9, 200,
            ))
        return result, service, simulator

    def test_ten_turn_budget_runs_t0_plus_ten_refinements_when_not_found(self):
        result, service, simulator = self.run_mock_interaction("reject")
        self.assertEqual([item["turn"] for item in result["turns"]], list(range(11)))
        self.assertEqual(simulator.simulate_turn.await_count, 10)
        self.assertEqual(service.embed_texts.call_count, 11)
        self.assertEqual(result["final"]["rank"], 12)

    def test_success_stops_model_calls_and_rank_is_retained_for_later_turns(self):
        result, service, simulator = self.run_mock_interaction("edit")
        self.assertEqual([item["rank"] for item in result["turns"]], [12, 1, 1])
        self.assertEqual(result["turns"][-1]["interaction_action"], "stop_found")
        self.assertEqual(simulator.simulate_turn.await_count, 1)
        self.assertEqual(service.embed_texts.call_count, 2)
        summary = e3.summarize_e3([{"methods": {"rair_full_qvfs": result}}], ["rair_full_qvfs"], [10], 10, fixed_cohort=True)
        self.assertEqual(summary["methods"]["rair_full_qvfs"]["turns"]["10"]["cumulative_success@10"], 1)


if __name__ == "__main__":
    unittest.main()
