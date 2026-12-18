"""Open dialogue check. Each reply is tried with four different correct answers."""
import argparse
from collections import Counter
from contextlib import closing
import json
from operator import and_
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def evaluate(hub, words, cases):
    counts = Counter()
    errors = Counter()
    for case in cases:
        for target, *scene in case["variants"]:
            for replies in case["replies"]:
                hub.forget("probe")
                notes = [hub.hear("probe", line) or {} for line in scene]
                question = hub.hear("probe", case["query"]) or {}
                for line in replies:
                    result = hub.hear("probe", line) or {}
                answer = words(result).partition("  [")[0].lower().rstrip(".")
                if not all(n.get("told") == 1 or n.get("status") == "noted" for n in notes):
                    status = "scene not recorded"
                elif not (question.get("clarify") or question.get("status") == "clarify"):
                    status = "no clarification"
                elif answer == target and result.get("from") in ("talk", "play"):
                    status = "correct"
                else:
                    status = "wrong" if result.get("key") or result.get("status") == "answer" else "no answer"
                counts[status] += 1
                if status != "correct":
                    errors[" / ".join((case["query"], *replies))] += 1
    return dict(counts=counts, failed=errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--code", type=Path, default=ROOT, help="read a different checkout with the same data")
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--intersection", action="store_true",
                        help="retain every recognized marker, but always intersect the candidate sets")
    args = parser.parse_args()
    sys.path.insert(0, str(args.code.resolve() / "teacher"))
    import hear
    import playroom

    if args.intersection:
        # Control for this probe process alone. Both modes use the same Reader.
        learned = hear.Reader().selections
        hear.Reader.selections = tuple(dict.fromkeys(model, and_) for model in learned)

    data = ROOT / "data"
    cases = json.loads((ROOT / "results" / "working-audit.json").read_text(encoding="utf-8"))
    with closing(playroom.hub() if args.play else
                 hear.hub(str(data / "kb"), str(data / "tok.json"), memory=":memory:")) as h:
        print(json.dumps(evaluate(h, hear.words, cases), ensure_ascii=False, indent=2))
