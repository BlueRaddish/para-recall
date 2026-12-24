import argparse
from collections import Counter, defaultdict
import json
from math import log1p
import re

from .evaluate import read
from .filing import folders


def terms(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected nonempty text")
    return re.findall(r"\w+", text.casefold())


class BM25:
    def __init__(self, documents):
        self.postings = defaultdict(list)
        self.size = len(documents)
        total = 0
        for key, text in sorted(documents.items()):
            tokens = terms(text)
            total += len(tokens)
            for term, count in Counter(tokens).items():
                self.postings[term].append((key, count, len(tokens)))
        if not total:
            raise ValueError("No indexable text")
        self.average = total / self.size

    def rank(self, query):
        scores = Counter()
        for term in sorted(set(terms(query))):
            rows = self.postings.get(term, ())
            weight = log1p((self.size - len(rows) + .5) / (len(rows) + .5))
            for key, freq, length in rows:
                scores[key] += weight * freq * 2.2 / (freq + 1.2 * (.25 + .75 * length / self.average))
        return sorted(scores, key=lambda k: (-scores[k], k))


def predict(kind, examples, queries):
    if kind == "filing":
        if examples.keys() & queries.keys():
            raise ValueError("Training/query ID overlap")
        for row in examples.values():
            folders([row["label"]])
    index = BM25({k: r["text"] for k, r in examples.items()})
    for key, query in queries.items():
        if set(query) != {"id", "text"}:
            raise ValueError("Only blind inputs are accepted")
        ranking = index.rank(query["text"])
        if kind == "filing":
            destinations = dict.fromkeys(examples[i]["label"] for i in ranking)
            yield dict(id=key, folders=list(destinations)[:3])
        else:
            yield dict(id=key, ranked=ranking)


def main():
    parser = argparse.ArgumentParser(description="Generate offline BM25 predictions as JSONL")
    parser.add_argument("kind", choices=["retrieval", "filing"])
    parser.add_argument("examples", help="Passage corpus or labeled training placements")
    parser.add_argument("queries", help="Blind query file")
    args = parser.parse_args()
    try:
        for row in predict(args.kind, read(args.examples), read(args.queries)):
            print(json.dumps(row))
    except (KeyError, ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
