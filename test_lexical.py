import unittest
from recallbench.lexical import BM25, predict


class Lexical(unittest.TestCase):
    def test_exact_and_empty(self):
        index = BM25({"a": "garden", "b": "F17 강수량", "c": "F17 강수량"})
        self.assertEqual(index.rank("f17 강수량"), ["b", "c"])
        self.assertEqual(index.rank("new"), [])

    def test_ranking(self):
        index = BM25({"a": "red green yellow blue", "b": "blue blue"})
        self.assertEqual(index.rank("blue"), ["b", "a"])

    def test_no_label_leakage(self):
        examples = {"a": dict(text="rain", label="Weather"), "b": dict(text="rain", label="Weather")}
        inputs = {"x": dict(id="x", text="rain")}
        self.assertEqual(list(predict("filing", examples, inputs)), [dict(id="x", folders=["Weather"])])
        with self.assertRaises(ValueError):
            list(predict("filing", examples, {"a": inputs["x"]}))
        inputs["x"]["history"] = ["a"]
        with self.assertRaises(ValueError):
            list(predict("retrieval", examples, inputs))
