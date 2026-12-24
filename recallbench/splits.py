import hashlib
import unicodedata
from difflib import SequenceMatcher

from .retrieval import identifiers


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def related(rows, similarity=.92):
    if not 0 < similarity <= 1:
        raise ValueError("Invalid similarity threshold")
    texts = {}
    for r in sorted(rows, key=lambda r: r["id"]):
        text = normalize(r["text"])
        if not text or not r["group"].strip():
            raise ValueError("Missing text or group")
        for key, (group, prior) in texts.items():
            if group == r["group"] or prior == text:
                yield r["id"], key
            elif 2 * min(len(text), len(prior)) >= similarity * (len(text) + len(prior)):
                matcher = SequenceMatcher(None, text, prior)
                if matcher.quick_ratio() >= similarity and matcher.ratio() >= similarity:
                    yield r["id"], key
        texts[r["id"]] = r["group"], text


def partition(rows, *, dev, test, seed="pilot"):
    identifiers([r["id"] for r in rows])
    if min(dev, test) < 1 or dev + test >= len(rows):
        raise ValueError("Reserve examples for all three splits")
    owner = {r["id"]: r["id"] for r in rows}

    def root(k):
        while owner[k] != k:
            k = owner[k]
        return k

    for a, b in related(rows):
        owner[root(a)] = root(b)
    clusters = {}
    for key in sorted(owner):
        clusters.setdefault(root(key), []).append(key)
    if len(clusters) < 3:
        raise ValueError("Too few independent groups")
    ordered = sorted(clusters.values(), key=lambda ids: hashlib.sha256(
        (seed + repr(ids)).encode()).digest())
    result = {}
    for label, size, reserve in [("test", test, 2), ("dev", dev, 1)]:
        subsets = {0: []}
        for i, ids in enumerate(ordered):
            for n, used in list(subsets.items()):
                if n < size and len(used) < len(ordered) - reserve:
                    candidate = used + [i]
                    if n + len(ids) not in subsets or len(candidate) < len(subsets[n + len(ids)]):
                        subsets[n + len(ids)] = candidate
        count = min((n for n in subsets if n), key=lambda n: (abs(n - size), n))
        for i in reversed(subsets[count]):
            result.update(dict.fromkeys(ordered.pop(i), label))
    for ids in ordered:
        result.update(dict.fromkeys(ids, "train"))
    return result
