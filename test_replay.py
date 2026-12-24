import unittest

from recallbench.replay import fuse, replay


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.timeline = {k: dict(id=k, group=g, turn=t) for k, g, t in [
            ("d", "one", 12), ("c", "one", 10), ("e", "two", 1),
            ("a", "one", 1), ("b", "one", 2)]}
        self.rows = {k: dict(id=k, ranked=[k]) for k in self.timeline}

    def run_replay(self, window=2):
        return {r["id"]: r["ranked"] for r in replay(self.timeline, self.rows, window)}

    def test_numeric_order_gaps_and_group_reset(self):
        result = self.run_replay()
        self.assertEqual(list(result), list("abcde"))
        self.assertEqual(result["a"], ["a"])
        self.assertEqual(result["d"], ["d", "c", "b"])
        self.assertEqual(result["e"], ["e"])

    def test_zero_window(self):
        self.assertEqual(self.run_replay(0), {k: [k] for k in self.timeline})

    def test_future_and_other_sessions_do_not_change_previous_results(self):
        before = self.run_replay()
        self.rows["d"]["ranked"] = ["surprise"]
        self.rows["e"]["ranked"] = []
        after = self.run_replay()
        for k in "abc":
            self.assertEqual(after[k], before[k])

    def test_repeat_and_empty_turn(self):
        self.rows["b"]["ranked"] = ["other", "a"]
        self.rows["c"]["ranked"] = []
        out = self.run_replay()
        self.assertEqual(out["b"], ["a", "other"])
        self.assertEqual(out["c"], ["a", "other"])

    def test_reject_label_and_invalid_inputs(self):
        for change in [dict(history=["secret"]), dict(id="wrong"), dict(turn=2),
                       dict(turn=True), dict(turn=-1), dict(group="")]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                list(replay(self.timeline | {"a": self.timeline["a"] | change}, self.rows))
        for change in [dict(text="test"), dict(id="b"), dict(ranked=["x", "x"])]:
            with self.assertRaises(ValueError):
                list(replay(self.timeline, self.rows | {"a": self.rows["a"] | change}))
        with self.assertRaises(ValueError):
            self.run_replay(-1)
        del self.rows["a"]
        with self.assertRaises(ValueError):
            self.run_replay()

    def test_ties_and_depth(self):
        self.assertEqual(fuse([(["b", "x"], 1), (["a", "x"], 1)], 1), ["a"])
        self.assertEqual(fuse([(["b", "x"], 1), (["a", "x"], 1)]), ["x", "a", "b"])
