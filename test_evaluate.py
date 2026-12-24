import unittest
from io import StringIO
from unittest.mock import patch

from recallbench.evaluate import compare, evaluate, read


class Evaluation(unittest.TestCase):
    def test_exact_coverage(self):
        for a, b in [({}, {}), ({"a": {}}, {}), ({"a": {}}, {"b": {}})]:
            with self.assertRaises(ValueError):
                evaluate(a, b)
        for body in ["", "{}", '{"id":"x","id":"y"}', '{"id":"x"}\n{"id":"x"}']:
            with patch("builtins.open", return_value=StringIO(body)):
                with self.assertRaises(ValueError):
                    read("data")

    def test_average_over_queries_and_paired_counts(self):
        labels = {k: dict(kind="retrieval", history=list(k), agent="x") for k in ["abc", "d"]}
        candidates = dict(abc=dict(ranked=list("abc")), d=dict(ranked=[]))
        report, new = evaluate(labels, candidates)
        self.assertEqual(report["scores"]["retrieval/x"]["overlap5"]["mean"], .5)
        _, old = evaluate(labels, dict(abc=dict(ranked=[]), d=dict(ranked=[])))
        self.assertEqual(compare(new, old)["overlap5"],
                         dict(n=2, mean_delta=.5, higher=1, equal=1, lower=0))

    def test_missing_predictions_are_not_abstentions(self):
        with self.assertRaises(ValueError):
            evaluate({"a": dict(kind="retrieval", abstain=True)}, {"a": dict(ranked=[])})
