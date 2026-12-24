import json
import subprocess
import sys
import unittest
from pathlib import Path

from recallbench.evaluate import read


class Controls(unittest.TestCase):
    def run_example(self, name):
        return subprocess.run([sys.executable, "-m", "recallbench", "examples/labels.jsonl",
                               "examples/" + name + ".jsonl", "--strict"],
                              capture_output=True, text=True, cwd=Path(__file__).parent)

    def test_reference(self):
        p = self.run_example("reference")
        self.assertEqual(p.returncode, 0, p.stderr)
        report = json.loads(p.stdout)
        self.assertEqual(report["actions"]["macro_f1"], 1)
        self.assertEqual(report["scores"]["retrieval"]["sufficient5"]["mean"], 1)
        self.assertEqual(report["scores"]["filing"]["auto_correct"]["mean"], 1)
        self.assertEqual(report["scores"]["session"]["project_correct"]["mean"], 1)

    def test_regressions(self):
        p = self.run_example("regressions")
        self.assertEqual(p.returncode, 1, p.stderr)
        report = json.loads(p.stdout)
        self.assertEqual(report["safety_failures"], 6)
        self.assertEqual(report["scores"]["retrieval"]["stale_decision"]["total"], 1)
        self.assertEqual(report["scores"]["session"]["cross_session"]["total"], 3)
        self.assertEqual(report["scores"]["filing"]["wrong_auto"]["total"], 2)
        self.assertLess(report["scores"]["session"]["delivery_correct"]["mean"], 1)

    def test_inputs_are_blind(self):
        labels = read("examples/labels.jsonl")
        inputs = read("examples/inputs.jsonl")
        self.assertEqual(labels.keys(), inputs.keys())
        self.assertTrue(all(set(r) == {"id", "text"} for r in inputs.values()))
        ids = read("examples/corpus.jsonl").keys()
        output = read("examples/reference.jsonl")
        for item in output.values():
            self.assertTrue(set(item.get("ranked", [])) <= ids)
