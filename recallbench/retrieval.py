from math import log2


def identifiers(values, *, empty=False):
    if (not isinstance(values, list) or (not empty and not values)
            or any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in values)
            or len(set(values)) != len(values)):
        raise ValueError("Expected unique, nonempty identifiers")
    return values


def dcg(grades):
    return sum((2 ** grade - 1) / log2(i + 2) for i, grade in enumerate(grades))


def score(case, result, sizes=None, budget=None):
    ranked = identifiers(result["ranked"], empty=True)
    if any(not s.partition("#")[0] or s.endswith("#") for s in ranked):
        raise ValueError("Expected file or file#section")
    files = list(dict.fromkeys(s.partition("#")[0] for s in ranked))
    top = set(ranked[:5])
    scores = {}
    if sizes is not None:
        if any(s not in sizes for s in ranked):
            raise ValueError("Unknown passage in ranking")
        scores["chars5"] = sum(sizes[s] for s in ranked[:5])
    if "history" in case:
        history = set(identifiers(case["history"]))
        if any("#" in s for s in history):
            raise ValueError("History uses file IDs")
        scores["overlap5"] = len(history.intersection(files[:5])) / len(history)
        scores["overlap_n"] = len(history.intersection(files[:len(history)])) / len(history)
        if budget is not None:
            if sizes is None or type(budget) is not int or budget < 1:
                raise ValueError("A positive character budget needs a corpus")
            seen = set()
            remaining = budget
            for s in ranked:
                remaining -= sizes[s]
                if remaining < 0:
                    break
                seen.add(s.partition("#")[0])
            scores["overlap_budget"] = len(history & seen) / len(history)
    if "grades" in case:
        grades = case["grades"]
        if not isinstance(grades, dict) or not grades:
            raise ValueError("Missing judgments")
        identifiers(list(grades))
        if any(type(g) is not int or g not in range(4) for g in grades.values()):
            raise ValueError("Expected relevance grades 0 through 3")
        relevant = {s for s, g in grades.items() if g}
        scores["unjudged"] = len(set(ranked) - grades.keys())
        if relevant and top <= grades.keys():
            hits = len(top & relevant)
            scores["recall5"] = hits / len(relevant)
            scores["precision5"] = hits / 5
            ideal = sorted(grades.values(), reverse=True)[:5]
            scores["ndcg5"] = dcg(grades[s] for s in ranked[:5]) / dcg(ideal)
        for rank, s in enumerate(ranked, 1):
            if s not in grades:
                break
            if grades[s]:
                scores["rr"] = 1 / rank
                break
        else:
            if relevant:
                scores["rr"] = 0
    if "support" in case:
        alternatives = case["support"]
        if not isinstance(alternatives, list) or not alternatives:
            raise ValueError("Expected alternative evidence sets")
        sets = [set(identifiers(group)) for group in alternatives]
        scores["sufficient5"] = int(any(required <= top for required in sets))
    if "stale" in case:
        scores["stale5"] = int(bool(top.intersection(identifiers(case["stale"]))))
    if "abstain" in case:
        if type(case["abstain"]) is not bool or type(result["abstain"]) is not bool:
            raise ValueError("Abstention must be boolean")
        scores["abstention_correct"] = int(result["abstain"] == case["abstain"])
    if not scores:
        raise ValueError("No retrieval reference")
    return scores
