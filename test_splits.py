import unittest

from recallbench.splits import partition, related


class Splits(unittest.TestCase):
    def test_same_session_and_variants_are_transitive(self):
        rows = [dict(id=str(i), group=str(i), text="topic " + str(i)*50) for i in range(12)]
        rows[0]["group"] = "1"
        rows[2]["text"] = rows[1]["text"].upper() + "."
        parts = partition(rows, dev=2, test=4)
        self.assertEqual(parts, partition(rows[::-1], dev=2, test=4))
        self.assertEqual(len({parts[str(i)] for i in range(3)}), 1)
        self.assertEqual(list(parts.values()).count("test"), 4)
        self.assertEqual(set(parts.values()), {"train", "test", "dev"})
        for a, b in related(rows):
            self.assertEqual(parts[a], parts[b])

    def test_cannot_fill_splits_by_leaking_duplicates(self):
        rows = [dict(id=str(i), group="shared", text=str(i)) for i in range(8)]
        with self.assertRaises(ValueError):
            partition(rows, dev=1, test=3)
        with self.assertRaises(ValueError):
            partition(rows[:1]*3, dev=1, test=1)
