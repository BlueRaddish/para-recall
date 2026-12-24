import argparse
from collections import Counter, deque
import json

from .evaluate import read
from .retrieval import identifiers


def fuse(rankings, depth=200):
    if type(depth) is not int or depth < 1:
        raise ValueError("Expected positive depth")
    scores = Counter()
    for ranking, weight in rankings:
        for rank, item in enumerate(identifiers(ranking, empty=True)[:depth], 1):
            scores[item] += weight / (60 + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))[:depth]


def chronological(timeline):
    seen = set()
    for key, row in timeline.items():
        if set(row) != {"id", "group", "turn"} or row["id"] != key:
            raise ValueError("Expected only id, group and turn")
        identifiers([key])
        identifiers([row["group"]])
        turn = row["turn"]
        if type(turn) is not int or turn < 0 or (row["group"], turn) in seen:
            raise ValueError("Expected unique nonnegative turn per session")
        seen.add((row["group"], turn))
    return sorted(timeline, key=lambda k: (timeline[k]["group"], timeline[k]["turn"]))


def replay(timeline, predictions, window=2):
    if not timeline or timeline.keys() != predictions.keys():
        raise ValueError("Expected one ranking per turn")
    if type(window) is not int or window < 0:
        raise ValueError("Expected nonnegative history length")
    previous = deque(maxlen=window)
    session = None
    for key in chronological(timeline):
        group = timeline[key]["group"]
        if group != session:
            previous.clear()
            session = group
        row = predictions[key]
        if set(row) != {"id", "ranked"} or row["id"] != key:
            raise ValueError("Expected only id and ranked")
        ranking = identifiers(row["ranked"], empty=True)[:200]
        inputs = [(ranking, 1.)]
        inputs.extend((items, .5 ** i) for i, items in enumerate(previous, 1))
        yield dict(id=key, ranked=fuse(inputs))
        previous.appendleft(ranking)


def main():
    parser = argparse.ArgumentParser(
        description="Replay independent search rankings using decayed reciprocal rank fusion "
                    "over the first 200 passages per turn. Outputs JSONL for the scorer.")
    parser.add_argument("timeline", help="JSONL with id, group (session) and integer turn")
    parser.add_argument("predictions", help="Blind JSONL with id and ranked passage IDs")
    parser.add_argument("--window", type=int, default=2,
                        help="Number of previous observed turns in this session (0 for standalone)")
    args = parser.parse_args()
    try:
        rows = list(replay(read(args.timeline), read(args.predictions), args.window))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    for row in rows:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
