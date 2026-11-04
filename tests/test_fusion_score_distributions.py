import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from Experiments.analyze_fusion_score_distributions import audit_score_pairs, describe, paired_cosines, read_run


class FusionScoreDistributionTests(unittest.TestCase):
    def test_paired_cosines_preserve_image_caption_alignment(self):
        queries = np.array([[1.0, 0.0], [0.0, 1.0]])
        images = np.array([[0.6, 0.8], [1.0, 0.0]])
        captions = np.array([[0.0, 1.0], [0.6, 0.8]])
        image_scores, text_scores = paired_cosines(queries, images, captions)
        np.testing.assert_allclose(image_scores, [0.6, 0.0])
        np.testing.assert_allclose(text_scores, [0.0, 0.8])
        np.testing.assert_allclose(0.9 * image_scores + 0.1 * text_scores, [0.54, 0.08])

    def test_statistics_use_population_std_and_linear_quantiles(self):
        stats = describe(np.array([0.0, 1.0]))
        self.assertEqual(stats["count"], 2)
        self.assertEqual(stats["mean"], 0.5)
        self.assertEqual(stats["std"], 0.5)
        self.assertAlmostEqual(stats["p05"], 0.05)
        self.assertAlmostEqual(stats["p95"], 0.95)
        with self.assertRaises(ValueError):
            describe(np.array([np.nan]))

    def test_audit_identifies_discrepancy_without_removing_pairs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example_score_pairs.npz"
            np.savez(path, image_scores=[0.6, 0.0], caption_scores=[0.0, 0.8],
                     logged_fused_scores=[0.56, 0.08], image_ids=["a.jpg", "b.jpg"],
                     texts=["query a", "query b", "caption a", "caption b"],
                     image_indices=[0, 1], query_text_indices=[0, 1],
                     caption_text_indices=[2, 3], samples=[1, 2], turns=[0, 1], result_ranks=[1, 2])
            audit = audit_score_pairs(path, 0.9)
            self.assertEqual(audit["pairs_above_threshold"], 1)
            self.assertEqual(audit["fraction_above_threshold"], 0.5)
            self.assertTrue(audit["outliers_retained_in_all_statistics"])
            with np.load(path, allow_pickle=False) as saved:
                self.assertEqual(len(saved["image_scores"]), 2)
            self.assertIn("a.jpg", Path(audit["outlier_csv"]).read_text(encoding="utf-8"))

    def test_stop_copies_excluded_but_real_no_op_searches_and_failures_counted(self):
        initial = {"turn": 0, "query": "pink dress", "rank": 1,
                   "top_ids": ["a.jpg"], "top_captions": ["a pink dress"], "top_scores": [0.4]}
        noop = {**initial, "turn": 1, "interaction_action": "no_op"}
        stopped = {**initial, "turn": 2, "interaction_action": "stop_found"}
        payload = {
            "config": {"retrieval_index": "fusion", "fusion_alpha": 0.9},
            "results": [
                {"image_id": "a", "methods": {"rair_full_qvfs": {"turns": [initial, noop, stopped]}}},
                {"image_id": "b", "error": "missing image"},
            ],
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            run = read_run(path, "rair_full_qvfs")
            self.assertEqual(len(run["records"]), 2)
            self.assertEqual(run["attempted_samples"], 2)
            self.assertEqual(run["successful_samples"], 1)
            self.assertEqual(run["failed_samples"], 1)
            self.assertEqual(run["excluded_stop_markers"], 1)
            payload["results"][0]["methods"]["rair_full_qvfs"]["turns"][0]["top_scores"] = []
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Misaligned"):
                read_run(path, "rair_full_qvfs")


if __name__ == "__main__":
    unittest.main()
