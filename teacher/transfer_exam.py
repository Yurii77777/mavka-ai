"""Paired dialogue exam. Only a list of utterances reaches the predictor."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def pairs(path):
    names, seen = set(), set()
    with path.open(encoding="utf-8") as rows:
        for line in rows:
            row = json.loads(line)
            name, turns, keys = row["id"], row["turns"], row["expect"]
            changes = [t for t in turns if isinstance(t, list)]
            if (not name or name in names or len(changes) != 1 or len(changes[0]) != 2
                    or not isinstance(turns[-1], str) or len(keys) != 2
                    or keys[0][1] == keys[1][1]):
                raise ValueError(f"{name}: need one intervention and two different answers")
            names.add(name)
            stories = []
            for i, (statuses, text, by) in enumerate(keys):
                story = tuple(t[i] if isinstance(t, list) else t for t in turns)
                if (not all(isinstance(t, str) and t.strip() for t in story) or story in seen
                        or len(statuses.split()) != len(story) or not text
                        or not isinstance(by, list) or not all(type(n) is int and n >= 0 for n in by)):
                    raise ValueError(f"{name}: invalid or repeated story")
                seen.add(story)
                stories.append((story, [statuses, text, by]))
            yield name, stories
    if not names:
        raise ValueError("empty exam")


def fingerprint(story):
    return sha256(json.dumps(story, ensure_ascii=False).encode()).hexdigest()


def predict(code, stream):
    sys.path.insert(0, str(code.resolve() / "teacher"))
    from playroom import Course, PlaySession
    course = Course(talk=None)
    for line in stream:
        story = json.loads(line)
        if not isinstance(story, list) or not story or not all(isinstance(t, str) for t in story):
            raise ValueError("expected a list of utterances")
        session = PlaySession(course)
        statuses = []
        for turn in story:
            reply = session.hear(turn)
            valid = reply.get("from") == "play" and not reply.get("incomplete")
            statuses.append(reply["status"] if valid else "-")
        yield [fingerprint(story), " ".join(statuses), reply.get("text"), list(reply.get("by", ()))]


def score(exam, predictions):
    passed = correct = total = text_only = 0
    failures = {}
    rows = iter(predictions)
    for name, pair in exam:
        total += 1
        for i, (story, expected) in enumerate(pair):
            row = next(rows, None)
            if not isinstance(row, list) or len(row) != 4 or row[0] != fingerprint(story):
                raise ValueError(f"{name}: missing or misaligned prediction")
            text_only += row[2] == expected[1]
            if row[1:] == expected:
                correct += 1
            else:
                failures.setdefault(name, {})[i] = row[1:]
        passed += name not in failures
    for _ in rows:
        raise ValueError("extra predictions")
    return {"pairs": [passed, total], "stories": [correct, 2 * total],
            "text_only": [text_only, 2 * total], "failures": failures}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("inputs", "score"):
        commands.add_parser(action).add_argument("exam", type=Path)
    commands.add_parser("predict").add_argument("--code", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.action == "score":
        print(json.dumps(score(pairs(args.exam), map(json.loads, sys.stdin)), ensure_ascii=False))
    else:
        results = (predict(args.code, sys.stdin) if args.action == "predict" else
                   (story for _, pair in pairs(args.exam) for story, _ in pair))
        for result in results:
            print(json.dumps(result, ensure_ascii=False))
