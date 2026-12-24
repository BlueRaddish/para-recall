import unittest
from recallbench.filing import action_report, score


class Filing(unittest.TestCase):
    def test_suggestions_do_not_imply_auto_success(self):
        result = dict(folders=["A/C", "A/B"], action="update", auto=True)
        c = dict(folders=["A/B"], action="update")
        s = score(c, result)
        self.assertEqual((s["parent"], s["exact"], s["top3"]), (1, 0, 1))
        self.assertEqual(s["wrong_auto"], 1)
        self.assertEqual(s["auto_correct"], 0)
        self.assertNotIn("auto_correct", score(c, dict(result, auto=False)))

    def test_placement_only_cannot_score_actions(self):
        self.assertEqual(score(dict(folders=["B/x", "C/y"]), dict(folders=["C/y"])),
                         dict(parent=1, exact=1, top3=1))

    def test_novelty_and_abstention(self):
        result = dict(folders=[], action="defer", auto=False)
        self.assertEqual(score(dict(action="defer"), result)["action_correct"], 1)
        self.assertEqual(score(dict(action="branch", folders=["A/B"]), result)["missed_branch"], 1)
        with self.assertRaises(ValueError):
            score(dict(action="defer"), dict(result, auto=True))

    def test_macro_counts_and_paths(self):
        report = action_report([("insert", "insert"), ("branch", "insert")])
        self.assertAlmostEqual(report["macro_f1"], 1/3)
        self.assertIsNone(action_report([])["macro_f1"])
        for invalid in ["../etc", "/tmp", "A//B", "a/./q", "C:/data", "."]:
            with self.assertRaises(ValueError):
                score(dict(folders=["B"]), dict(folders=[invalid]))
