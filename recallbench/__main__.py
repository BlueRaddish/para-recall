import argparse
import json

from .evaluate import compare, evaluate, read


def main():
    parser = argparse.ArgumentParser(description="Score paired JSONL files by case ID.",
        epilog="""Each UTF-8 line is an object with a unique id. Use examples/ as a contract.
Retrieval labels accept history (files), support (alternative complete sets of
passage IDs), grades (0 to 3), stale (passages) or abstain (boolean). Return
ranked passage IDs, optionally abstain. File IDs precede # in each passage ID.
Unjudged passages suppress affected relevance scores. Precision@5 uses five
slots. Filing labels use folders and optionally action. Return up to three
folders, action and auto for action cases. Session records compare project,
access, deliver and permitted sources. Include observed measurements only when
actually recorded. Missing metrics are omitted. Check each metric's n.
Use --baseline for paired deltas on matched observations. Negative cost deltas
are savings. Strict mode counts observed failures, not missing observations.
Run python -m unittest for positive and negative examples.""",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels")
    parser.add_argument("predictions")
    parser.add_argument("--baseline", help="Score a second run and report candidate minus baseline")
    parser.add_argument("--corpus", help="Validate ranked passage IDs against id/text JSONL")
    parser.add_argument("--budget", type=int, help="Measure history coverage within a whole-passage character budget")
    parser.add_argument("--strict", action="store_true", help="Exit 1 on observed safety failures")
    args = parser.parse_args()
    try:
        labels = read(args.labels)
        if args.budget is not None and (not args.corpus or args.budget < 1):
            parser.error("A positive budget requires --corpus")
        sizes = None
        if args.corpus:
            sizes = {}
            for key, row in read(args.corpus).items():
                if not isinstance(row.get("text"), str) or not row["text"].strip():
                    parser.error("Empty or missing corpus text")
                sizes[key] = len(row["text"])
        report, cases = evaluate(labels, read(args.predictions), sizes, args.budget)
        if args.budget is not None:
            report["budget_chars"] = args.budget
        if args.baseline:
            baseline, original = evaluate(labels, read(args.baseline), sizes, args.budget)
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
