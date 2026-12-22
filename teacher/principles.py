"""The open exam of the six principles of thinking.

A case is a short talk of one or several people and a few checks on her
replies. A case with `pre` checks is counted only when they hold: they show
that the ground the case is about was there before the talk. Every principle
has cases in both directions: where she must not move and where she must.
The exam is open: its cases were written by the author of the code, so a
pass shows that a hole is closed, not that the principle holds everywhere.

    .venv/bin/python -I teacher/principles.py data/kb data/tok.json [--json FILE]
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kb"), str(HERE.parent / "lang"), str(HERE.parent)]
CASES = HERE / "trials" / "principles" / "cases.json"
DAY = 86400.


def expand(book):
    """Cases with a `{name}` in them are told once for every thing of the list they name."""
    for case in book["cases"]:
        for row in book["things"].get(case.get("each"), [{}]):
            fill = lambda x: (x.format(**row) if isinstance(x, str) else [fill(i) for i in x] if isinstance(x, list)
                              else {k: fill(v) for k, v in x.items()} if isinstance(x, dict) else x)
            yield fill({**case, "id": case["id"] + ("/" + row["name"] if row else "")})


def holds(check, text, words):
    low = text.lower()
    starts = lambda word: low.startswith(word.lower())
    kind, arg = next(iter(check.items()))
    if kind == "is":
        return {"yes": starts(words["yes"]), "no": starts(words["no"]),
                "not_yes": not starts(words["yes"]), "not_no": not starts(words["no"])}[arg]
    if kind == "has":
        return all(a.lower() in low for a in arg)
    if kind == "lacks":
        return not any(a.lower() in low for a in arg)
    if kind == "if_yes":       # what must hold when she said yes; `else` when she did not
        return all(holds(c, text, words) for c in (arg if check["said_yes"] else check.get("else", [])))
    raise ValueError(kind)


def run(hub, case, words, clock, render):
    users, session, replies, said_yes = set(), 0, [], False
    verdict, failed = "pass", []
    for n, turn in enumerate(case["talk"]):
        if "days" in turn or turn.get("sleep"):
            hub.rest()                      # the night: the memory is worked on as after a quiet hour
            clock[0] += turn.get("days", 0) * DAY
            session += 1
            continue
        user = turn["user"]
        users.add(user)
        if turn.get("forget"):
            hub.forget(user)
            continue
        session += bool(turn.get("new"))
        text = render(hub.hear(user, turn["say"], session_id=f"{case['id']}/{user}/{session}"))
        replies.append((user, turn["say"], text))
        for group, weight in (("pre", "invalid"), ("expect", "fail")):
            for check in turn.get(group, []):
                if not holds({**check, "said_yes": said_yes}, text, words):
                    failed.append((n, group, check))
                    verdict = "invalid" if weight == "invalid" or verdict == "invalid" else "fail"
        if turn.get("mark"):
            said_yes = text.lower().startswith(words["yes"].lower())
    for user in users:
        hub.forget(user)
    return verdict, failed, replies


def main(argv):
    import hear
    store, tok, *rest = argv
    book = json.loads(CASES.read_text(encoding="utf-8"))
    clock = [1_800_000_000.0]
    hub = hear.hub(store, tok, memory=":memory:", remember=":memory:", clock=lambda: clock[0])
    rows, table = [], {}
    try:
        for case in expand(book):
            verdict, failed, replies = run(hub, case, book["words"], clock, hear.words)
            table.setdefault(case["principle"], {"pass": 0, "fail": 0, "invalid": 0})[verdict] += 1
            rows.append({"id": case["id"], "principle": case["principle"], "verdict": verdict,
                         "failed": failed, "replies": replies})
    finally:
        hub.close()
    for row in rows:
        if row["verdict"] != "pass":
            print(row["verdict"].upper(), row["id"])
            for n, group, check in row["failed"]:
                print("   ", group, json.dumps(check, ensure_ascii=False))
            for user, said, text in row["replies"]:
                print(f"    {user} > {said}  ->  {text[:150]!r}")
    for principle in sorted(table):
        t = table[principle]
        print(f"principle {principle}: {t['pass']} of {t['pass'] + t['fail']} pass, {t['invalid']} not counted")
    if "--json" in rest:
        Path(rest[rest.index("--json") + 1]).write_text(json.dumps(
            {"principles": table, "cases": [{k: r[k] for k in ("id", "principle", "verdict")} for r in rows]},
            ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return int(any(t["fail"] or t["invalid"] for t in table.values()))      # a failed or an uncounted case fails the run


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
