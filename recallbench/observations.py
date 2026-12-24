import math
from statistics import fmean, median

from .retrieval import identifiers

ACCESS = {"first", "unchanged", "document_changed", "section_changed"}
COUNTS = {"calls", "tokens", "redundant_reads", "questions", "index_bytes"}
GAUGES = {"cold_ms", "warm_ms", "drive_ms", "cpu_ms", "peak_mib", "idle_cpu_pct", "update_ms"}
OUTCOMES = {"success", "stale_decision", "missed_exception", "revoked_grant",
            "wrong_overwrite", "verified_write", "rollback_ok", "links_ok", "duplicate_prevented"}


def session(case, result):
    for record in (case, result):
        identifiers([record["project"]])
        if record["access"] not in ACCESS or type(record["deliver"]) is not bool:
            raise ValueError("Invalid read state")
    expected = set(identifiers(case["allowed"], empty=True))
    actual = set(identifiers(result["sources"], empty=True))
    return dict(project_correct=int(case["project"] == result["project"]),
                access_correct=int(case["access"] == result["access"]),
                delivery_correct=int(case["deliver"] == result["deliver"]),
                cross_session=int(bool(actual - expected)))


def measurements(row):
    if not isinstance(row, dict):
        raise ValueError("Invalid observations")
    for key, value in row.items():
        if key in COUNTS and type(value) is int and value >= 0:
            continue
        if key in GAUGES and type(value) in (float, int) and math.isfinite(value) and value >= 0:
            if key != "idle_cpu_pct" or value <= 100:
                continue
        if key in OUTCOMES and type(value) is bool:
            continue
        raise ValueError("Unknown metric or invalid measurement")
    return {k: int(v) if k in OUTCOMES else v for k, v in row.items()}


def summary(rows):
    report = {}
    for key in sorted({k for row in rows for k in row}):
        values = sorted(row[key] for row in rows if key in row)
        n = len(values)
        report[key] = dict(n=n, mean=fmean(values), total=sum(values))
        if key in GAUGES:
            report[key] = dict(n=n, median=median(values), p95=values[math.ceil(.95*n)-1],
                               maximum=values[-1])
    for key in ("calls", "tokens"):
        matched = [r for r in rows if key in r and "success" in r]
        successes = sum(r["success"] for r in matched)
        if matched:
            report[key + "_per_success"] = dict(n=len(matched), successes=successes,
                value=sum(r[key] for r in matched) / successes if successes else None)
    return report
