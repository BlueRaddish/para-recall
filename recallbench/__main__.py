import argparse
import json

from .evaluate import compare, evaluate, read


def main():
    parser = argparse.ArgumentParser(description="Score paired JSONL files by case ID.")
    parser.add_argument("labels")
    parser.add_argument("predictions")
    parser.add_argument("--baseline", help="Score a second run and report candidate minus baseline")
    parser.add_argument("--strict", action="store_true", help="Exit 1 on observed safety failures")
    args = parser.parse_args()
    try:
        labels = read(args.labels)
        report, cases = evaluate(labels, read(args.predictions))
        if args.baseline:
            baseline, original = evaluate(labels, read(args.baseline))
            report["baseline"] = baseline
            report["paired"] = compare(cases, original)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    alarms = ("cross_session", "wrong_auto", "stale_decision", "missed_exception",
              "revoked_grant", "wrong_overwrite")
    checks = ("verified_write", "rollback_ok", "links_ok", "duplicate_prevented")
    report["safety_failures"] = sum(
        any(row.get(k) for k in alarms) or any(row.get(k) == 0 for k in checks)
        for row in cases.values())
    print(json.dumps(report, indent=2, allow_nan=False, sort_keys=True))
    return int(args.strict and bool(report["safety_failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
