import json
from collections import defaultdict

from . import filing, observations, retrieval

SCORERS = {"retrieval": retrieval.score, "filing": filing.score, "session": observations.session}


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Repeated key")
    return obj


def read(path):
    rows = {}
    with open(path, encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            try:
                row = json.loads(line, object_pairs_hook=_object)
                key = retrieval.identifiers([row["id"]])[0]
                if key in rows:
                    raise ValueError("Duplicate ID")
            except (ValueError, TypeError, KeyError):
                raise ValueError(f"Invalid record or duplicate ID on line {n}") from None
            rows[key] = row
    if not rows:
        raise ValueError("Empty dataset")
    return rows


def evaluate(labels, predictions, sizes=None, budget=None):
    if not labels or labels.keys() != predictions.keys():
        raise ValueError("Expected exactly one prediction for every label")
    buckets = defaultdict(list)
    pairs = []
    details = {}
    for i, (key, case) in enumerate(labels.items(), 1):
        result = predictions[key]
        try:
            kind = case["kind"]
            if kind == "retrieval":
                values = retrieval.score(case, result, sizes, budget)
            else:
                values = SCORERS[kind](case, result)
            values.update(observations.measurements(result.get("observed", {})))
            if "agent" in case:
                agent = retrieval.identifiers([case["agent"]])[0]
                buckets[kind + "/" + agent].append(values)
            if kind == "filing" and "action" in case:
                pairs.append((case["action"], result["action"]))
        except (TypeError, KeyError, ValueError, OverflowError):
            raise ValueError(f"Invalid reference or prediction at case {i}") from None
        buckets[kind].append(values)
        details[key] = values
    return dict(cases=len(labels), scores={k: observations.summary(v) for k, v in buckets.items()},
                actions=filing.action_report(pairs)), details


def compare(left, right):
    if not left or left.keys() != right.keys():
        raise ValueError("Mismatched comparison")
    deltas = defaultdict(list)
    for key, scores in left.items():
        for metric in scores.keys() & right[key].keys():
            deltas[metric].append(scores[metric] - right[key][metric])
    return {k: dict(n=len(ds), mean_delta=sum(ds)/len(ds), higher=sum(x > 0 for x in ds),
                    equal=ds.count(0), lower=sum(x < 0 for x in ds))
            for k, ds in sorted(deltas.items())}
