import unittest

from recallbench.observations import measurements, session, summary


class Observations(unittest.TestCase):
    def test_parent_context_does_not_grant_other_session_access(self):
        case = dict(project="child", access="unchanged", deliver=True, allowed=["child", "shared"])
        pred = dict(project="parent", access="unchanged", deliver=False, sources=["shared", "sibling"])
        self.assertEqual(session(case, pred),
                         dict(project_correct=0, access_correct=1, delivery_correct=0, cross_session=1))

    def test_reporting_counts_failures_and_missing_values(self):
        rows = [dict(success=0, calls=2), dict(success=1, calls=3), {}]
        self.assertEqual(summary(rows)["calls_per_success"]["value"], 5)
        self.assertIsNone(summary(rows[:1])["calls_per_success"]["value"])
        self.assertEqual(summary(rows)["calls"]["n"], 2)
        self.assertNotIn("tokens", summary(rows))

    def test_cost_bounds(self):
        for k, v in [("success", 1), ("cpu_ms", -1), ("calls", 0.5), ("warm_ms", float("nan")),
                     ("idle_cpu_pct", 101), ("wrong_name", False)]:
            with self.assertRaises(ValueError):
                measurements({k: v})
        rows = [measurements(dict(warm_ms=i)) for i in range(1, 21)]
        self.assertEqual(summary(rows)["warm_ms"],
                         dict(n=20, median=10.5, p95=19, maximum=20))
