import json
import tempfile
import unittest
from pathlib import Path

from Experiments.analyze_qvfs_document_frequency import load_contexts, pool_statistics, summarize_histogram
from Services.QVFSService import QVFS


class DocumentFrequencyTests(unittest.TestCase):
    def test_normalization_is_a_token_set_key_without_lemmatization(self):
        qvfs = QVFS(embedding_service=None)
        self.assertEqual(qvfs.normalized_fact_key("A RED shirt!"), "red shirt")
        self.assertEqual(qvfs.normalized_fact_key("The shirt is red"), "red shirt")
        self.assertNotEqual(qvfs.normalized_fact_key("red shirts"), "red shirt")

    def test_frequency_counts_candidates_once_but_retains_scored_fact_occurrences(self):
        result = pool_statistics([["red shirt", "red shirt", "person"], ["red shirt", "blue pants"], ["green hat"]])
        self.assertEqual(result["occurrences"].tolist(), [0, 3, 3, 0])
        self.assertEqual(result["distinct"].tolist(), [0, 3, 1, 0])
        self.assertEqual(result["candidate_occurrences_with_varying_discriminativeness"], 2)
        self.assertEqual(summarize_histogram(result["occurrences"], 3)["df_gt_1_fraction"], 0.5)

    def test_empty_key_uses_implementation_fallback(self):
        result = pool_statistics([[""], ["red shirt"]])
        self.assertEqual(result["occurrences"].tolist(), [0, 2, 0])
        self.assertEqual(result["empty_normalized_fact_occurrences"], 1)
        self.assertEqual(result["distinct"].tolist(), [0, 1, 0])

    def test_context_uses_retrieval_before_feedback_and_ignores_stop_copies(self):
        turns = [
            {"turn": 0, "top_ids": ["a.jpg", "b.jpg"]},
            {"turn": 1, "top_ids": ["b.jpg", "c.jpg"], "candidate_evidence_top_ids": ["a.jpg", "b.jpg"]},
            {"turn": 2, "interaction_action": "stop_found", "top_ids": ["b.jpg", "c.jpg"]},
        ]
        payload = {"config": {"evidence_top_k": 2}, "results": [
            {"methods": {"rair_full_qvfs": {"turns": turns}}}, {"error": "missing target"},
        ]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            run = load_contexts(path, "rair_full_qvfs")
            self.assertEqual(len(run["contexts"]), 1)
            self.assertEqual(run["contexts"][0]["image_paths"], ["a.jpg", "b.jpg"])
            self.assertEqual(run["failed_samples"], 1)


if __name__ == "__main__":
    unittest.main()
