"""Paired dialogue exam. Only a list of utterances reaches the predictor."""
import argparse
from contextlib import closing, nullcontext
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def pairs(path, *, chat=False):
    """One changed turn per pair. Keep the original evidence test by default."""
    names, seen = set(), set()
    with path.open(encoding="utf-8") as rows:
        for line in rows:
            row = json.loads(line)
            name, turns = row["id"], row["turns"]
            keys = row["expect_chat" if chat else "expect"]
            change = row.get("change", "evidence")
            changes = [t for t in turns if isinstance(t, list)]
            if (not name or name in names or len(changes) != 1 or len(changes[0]) != 2
                    or len(keys) != 2 or any(not isinstance(k, list) or len(k) != 3 for k in keys)):
                raise ValueError(f"{name}: expected one intervention and two answer keys")
            question = isinstance(turns[-1], list)
            same = keys[0][1] == keys[1][1]
            if not {"evidence": not question and not same, "question": question and not same,
                    "wording": same}.get(change):
                raise ValueError(f"{name}: inconsistent intervention or answers")
            names.add(name)
            stories = []
            for i, (statuses, text, by) in enumerate(keys):
                story = tuple(t[i] if isinstance(t, list) else t for t in turns)
                if (not all(isinstance(t, str) and t.strip() for t in story) or story in seen
                        or not isinstance(statuses, str) or len(statuses.split()) != len(story)
                        or not isinstance(text, str) or not text.strip()
                        or not isinstance(by, list) or not all(valid_id(n) for n in by)):
                    raise ValueError(f"{name}: invalid or repeated story")
                seen.add(story)
                stories.append((story, [statuses, text, by]))
            yield name, stories
    if not names:
        raise ValueError("empty exam")


def fingerprint(story):
    return sha256(json.dumps(story, ensure_ascii=False).encode()).hexdigest()


def valid_id(n):
    # Scene steps have indices. Personal events have string identifiers.
    return (type(n) is int and n >= 0) or (isinstance(n, str) and bool(n.strip()))


def outcome(reply):
    """Keep the origin even when the text alone happens to be correct."""
    if not reply:
        return "none"
    source = reply.get("from") or "public"
    status = reply.get("status")
    if reply.get("told") == 0 and not reply.get("key"):
        status = "unread"
    elif reply.get("incomplete") or reply.get("unread"):
        status = "incomplete"
    elif reply.get("clarify"):
        status = "clarify"
    elif "told" in reply:
        status = "told"
    elif not status:
        status = "answer" if reply.get("key") or reply.get("text") else "missing"
    return f"{source}.{status}"


def predict(code, stream, *, chat=None, live=False):
    sys.path.insert(0, str(code.resolve() / "teacher"))
    if chat:
        import hear
        model = closing(hear.hub(*chat, memory=":memory:"))
    else:
        from playroom import Course, PlaySession
        course = Course() if live else Course(talk=None)
        model = nullcontext()
    with model as hub:
        for line in stream:
            story = json.loads(line)
            if not isinstance(story, list) or not story or not all(isinstance(t, str) for t in story):
                raise ValueError("expected a list of utterances")
            if chat:
                hub.forget("test")
                say = partial(hub.hear, "test")
            else:
                say = PlaySession(course).hear
            statuses = []
            for turn in story:
                raw = say(turn)
                reply = raw or {}
                if live:
                    statuses.append(outcome(raw))
                else:
                    valid = reply.get("from") == "play" and not reply.get("incomplete")
                    statuses.append(reply["status"] if valid else "-")
            text = hear.words(raw) if chat else reply.get("text")
            yield [fingerprint(story), " ".join(statuses), text, list(reply.get("by", ()))]


def score(exam, predictions, *, summary=False):
    passed = correct = total = text_only = final = 0
    failures = {}
    rows = iter(predictions)
    for name, pair in exam:
        total += 1
        complete = True
        for i, (story, expected) in enumerate(pair):
            row = next(rows, None)
            if not isinstance(row, list) or len(row) != 4 or row[0] != fingerprint(story):
                raise ValueError(f"{name}: missing or misaligned prediction")
            if not isinstance(row[3], list) or not all(valid_id(n) for n in row[3]):
                raise ValueError(f"{name}: invalid evidence")
            text_only += row[2] == expected[1]
            final += row[2:] == expected[1:]
            if row[1:] == expected:
                correct += 1
            else:
                complete = False
                if not summary:
                    failures.setdefault(name, {})[i] = row[1:]
        passed += complete
    for _ in rows:
        raise ValueError("extra predictions")
    report = {"pairs": [passed, total], "stories": [correct, 2 * total],
              "text_only": [text_only, 2 * total], "final": [final, 2 * total]}
    if not summary:
        report["failures"] = failures
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("inputs", "score"):
        command = commands.add_parser(action)
        command.add_argument("exam", type=Path)
        command.add_argument("--chat", action="store_true", help="use the expect_chat answer key")
        if action == "score":
            command.add_argument("--summary", action="store_true", help="only totals and exam SHA-256")
    predictor = commands.add_parser("predict")
    predictor.add_argument("--code", type=Path, default=ROOT)
    predictor.add_argument("--live", action="store_true",
                           help="use normal reader weights and record the source of each turn")
    predictor.add_argument("--chat", nargs=2, metavar=("STORE", "TOKENIZER"),
                           help="use ordinary dialogue with an in-memory journal")
    args = parser.parse_args()
    if args.action == "score":
        report = score(pairs(args.exam, chat=args.chat), map(json.loads, sys.stdin), summary=args.summary)
        if args.summary:
            report["sha256"] = sha256(args.exam.read_bytes()).hexdigest()
        print(json.dumps(report, ensure_ascii=False))
    else:
        results = (predict(args.code, sys.stdin, chat=args.chat, live=args.live) if args.action == "predict" else
                   (story for _, pair in pairs(args.exam, chat=args.chat) for story, _ in pair))
        for result in results:
            print(json.dumps(result, ensure_ascii=False))
