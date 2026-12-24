import unittest
from math import log2

from recallbench.retrieval import score


class Retrieval(unittest.TestCase):
    def test_exact_budget_boundary_counts_all_passages(self):
        c = dict(history=["a", "b"])
        sizes = {"a#1": 2, "a#2": 4, "b": 1}
        p = dict(ranked=list(sizes))
        for limit, expected in [(1, 0), (2, .5), (6, .5), (7, 1), (8, 1)]:
            self.assertEqual(score(c, p, sizes, limit)["overlap_budget"], expected)
        with self.assertRaises(ValueError):
            score(c, dict(ranked=["missing"]), sizes, 10)

    def test_file_overlap_is_distinct_from_section_quality(self):
        c = dict(history=["a", "b", "c"], support=[["a#1", "b", "c"], ["a#1", "d"]])
        p = dict(ranked=["a#1", "a#2", "b", "d"])
        self.assertEqual(score(c, p), dict(overlap5=2/3, overlap_n=2/3, sufficient5=1))
        p["ranked"] = ["a#2", "b", "c"]
        self.assertEqual(score(c, p)["sufficient5"], 0)

    def test_rank_and_graded_relevance(self):
        c = dict(grades={"a": 2, "b": 1, "old": 0}, stale=["old"])
        s = score(c, dict(ranked=["old", "b"]))
        self.assertEqual((s["recall5"], s["precision5"], s["rr"], s["stale5"]), (.5, .2, .5, 1))
        self.assertAlmostEqual(s["ndcg5"], (1/log2(3))/(3+1/log2(3)))
        self.assertEqual(score(c, dict(ranked=[]))["rr"], 0)

    def test_unjudged_and_abstention(self):
        s = score(dict(grades={"a": 1}), dict(ranked=["other", "a"]))
        self.assertEqual(s, {"unjudged": 1})
        self.assertEqual(score(dict(abstain=True), dict(ranked=[], abstain=True))["abstention_correct"], 1)

    def test_no_duplicate_credit(self):
        for ranking in [["a", "a"], ["#missing"], ["a#"], "a", [None]]:
            with self.assertRaises(ValueError):
                score(dict(history=["a"]), dict(ranked=ranking))

    def test_history_larger_than_five(self):
        files = list("abcdef")
        self.assertEqual(score(dict(history=files), dict(ranked=files)),
                         dict(overlap5=5/6, overlap_n=1))
