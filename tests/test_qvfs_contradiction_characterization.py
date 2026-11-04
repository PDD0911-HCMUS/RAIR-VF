"""Characterize the existing heuristic, including known semantic failure cases."""

import unittest

from Services.QVFSService import QVFS


class ContradictionCharacterizationTests(unittest.TestCase):
    def setUp(self):
        self.qvfs = QVFS(embedding_service=None)

    def flag(self, query, fact):
        return self.qvfs.contradiction_penalty(self.qvfs.tokenize(query), self.qvfs.tokenize(fact))

    def test_complete_pair_list_and_symmetric_matching(self):
        pairs = [
            ("inside", "outside"), ("indoor", "outdoor"), ("indoors", "outdoors"),
            ("day", "night"), ("black", "white"), ("standing", "sitting"),
            ("sitting", "lying"), ("laying", "standing"), ("grass", "floor"),
        ]
        self.assertEqual(self.qvfs.contradiction_pairs, pairs)
        for left, right in pairs:
            with self.subTest(pair=(left, right)):
                self.assertEqual(self.flag(left, right), 1.0)
                self.assertEqual(self.flag(right, left), 1.0)
        self.assertEqual(self.flag("lying", "standing"), 0.0)

    def test_no_is_filtered_and_can_cause_a_missed_contradiction(self):
        self.assertEqual(self.qvfs.tokenize("no other people"), {"other", "people"})
        self.assertEqual(self.flag("a woman feeding a bird", "no other people"), 0.0)
        self.assertEqual(self.flag("other people are visible", "no other people"), 0.0)

    def test_negation_overlap_can_penalize_compatible_constraints(self):
        self.assertEqual(self.flag("a person without a hat", "a person without a hat"), 1.0)
        self.assertEqual(self.flag("not sitting", "not sitting"), 1.0)
        self.assertEqual(self.flag("a person in a park", "not visible"), 0.0)

    def test_pair_rule_ignores_negation_scope_and_entity_alignment(self):
        self.assertEqual(self.flag("a person not sitting", "a person standing"), 1.0)
        self.assertEqual(self.flag("a black shirt", "white pants"), 1.0)
        self.assertEqual(self.flag("black indoors standing", "white outdoors sitting"), 1.0)


if __name__ == "__main__":
    unittest.main()
