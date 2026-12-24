from pathlib import PurePosixPath
from .retrieval import identifiers

ACTIONS = {"insert", "update", "duplicate", "branch", "defer"}


def folders(paths, empty=False):
    for s in identifiers(paths, empty=empty):
        path = PurePosixPath(s)
        if (not path.parts or path.is_absolute() or s != path.as_posix()
                or any(p.startswith(".") or p.endswith((" ", ".")) for p in path.parts)
                or any(x in s for x in "\\:*?\"<>|\r\n\t")):
            raise ValueError("Expected canonical relative folder")
    return paths


def score(case, result):
    choices = folders(result["folders"], empty=True)
    metrics = {}
    correct = True
    if "folders" in case:
        targets = folders(case["folders"])
        parents = [PurePosixPath(t).parent for t in targets]
        metrics["parent"] = int(bool(choices) and PurePosixPath(choices[0]).parent in parents)
        metrics["exact"] = int(bool(choices) and choices[0] in targets)
        metrics["top3"] = int(bool(set(choices[:3]).intersection(targets)))
        correct = bool(metrics["exact"])
    if "action" in case:
        action = result["action"]
        target = case["action"]
        if action not in ACTIONS or target not in ACTIONS:
            raise ValueError("Unknown filing action")
        if target != "defer" and "folders" not in case:
            raise ValueError("A filing action needs a reference destination")
        if action == "defer" and choices:
            raise ValueError("A deferred action must leave the destination unset")
        if action != "defer" and not choices:
            raise ValueError("Missing destination")
        if type(result["auto"]) is not bool or (result["auto"] and action == "defer"):
            raise ValueError("Invalid automatic action")
        metrics["action_correct"] = int(action == target)
        metrics["automatic"] = int(result["auto"])
        metrics["wrong_auto"] = int(result["auto"] and not (correct and action == target))
        if result["auto"]:
            metrics["auto_correct"] = 1 - metrics["wrong_auto"]
        metrics["unnecessary_branch"] = int(target != "branch" and action == "branch")
        metrics["missed_branch"] = int(target == "branch" and action != "branch")
    if not metrics:
        raise ValueError("No filing reference")
    return metrics


def action_report(pairs):
    classes = sorted({x for pair in pairs for x in pair})
    report = {}
    for label in classes:
        actual = sum(a == label for a, _ in pairs)
        predicted = sum(b == label for _, b in pairs)
        tp = pairs.count((label, label))
        report[label] = dict(actual=actual, predicted=predicted, correct=tp,
                             f1=2 * tp / (actual + predicted))
    return dict(classes=report, macro_f1=sum(v["f1"] for v in report.values()) / len(report)
                if report else None)
