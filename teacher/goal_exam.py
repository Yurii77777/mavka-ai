"""Ask the experimental path reader and check its actual result (read-only)."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import intent_exam as exam
import goal
import intent


def attributes(kb, dst):
    """Only positive observations. A scalar or unlinked result can have none."""
    if dst is None:
        return ()
    ref = kb.referent(dst)
    kinds = ref[0].split(",") if ref and ref[0] else ()
    query = "select distinct concept from edge where src=? and p>=0.5 order by concept"
    traits = kb.graph().execute(query, (dst,))
    return tuple([("kind", k) for k in kinds] + [("edge", f) for f, in traits])


def lessons(kb, subset=None):
    """Augment only selected training questions. Never select the answer key."""
    query = "select q, steps from composition where stage='composition-fit'"
    args = ()
    if subset is not None:
        requested = {q: tuple(p) for q, p in subset}
        if len(requested) != len(subset):
            raise ValueError("duplicate training question")
        query += " and q in (select value from json_each(?))"
        args = (json.dumps(list(requested)),)
    result = []
    for q, data in kb.graph().execute(query + " order by eid", args):
        steps = json.loads(data)
        path = tuple(f for f, dst in steps)
        if subset is not None and requested.pop(q, None) != path:
            raise ValueError("training path differs from the store")
        result.append((q, path, attributes(kb, steps[-1][1]) if steps else ()))
    if subset is not None and requested:
        raise ValueError("unknown training question")
    return result


def check(kb, verify, text, anchor, route, result):
    """Release only the current execution of the same plan from the same subject."""
    if not result or not result.get("key"):
        return {}, goal.Decision("no_answer")
    current = exam.follow(kb, anchor, route)
    if not current.get("chain") or result != current:
        return {}, goal.Decision("invalid_proof")

    def execute(steps):
        return exam.follow(kb, anchor, steps).get("key") or None

    chain = current["chain"]
    actions = tuple(s["concept"] for s in chain)
    decision = verify(text, actions, attributes(kb, chain[-1]["dst"]), current["key"], execute)
    return (current if decision.reason == "accept" else {}), decision


def subject(answer):
    trace = answer.get("chain") or (answer.get("stopped") or {}).get("trace")
    return trace[0]["thing"] if trace else answer.get("thing")


def models(reader, items, policy=None, error_cost=1.0):
    examples = [(exam.encode(q, reader), p, a) for q, p, a in items]
    routes = [(t, p) for t, p, _ in examples]
    lexicon = intent.lexical(routes)
    plan = intent.fit(routes, exam.sentence, link_features=exam.dependencies, lexicon=lexicon)
    return plan, goal.verifier(examples, lexicon=lexicon, policy=policy, error_cost=error_cost)


def experience(kb, reader, items):
    """Hold out about a third of the selected lessons, grouped by nested path.

    Keep their subjects out of the inner fit. Only the training grader has
    keys, and it never sends a desired answer or path into the verifier.
    """
    groups, held = {}, set()
    for q, path, _ in items:
        group = path if len(path) > 1 else q
        tag = groups.setdefault(group, exam.digest(q))
        if int(tag[:8], 16) % 3 == 0:
            held.add(q)
    query = """select q, anchor, reading, key from composition
               where stage='composition-fit' and q in (select value from json_each(?))"""
    attempts = {q: (a, dict(reading=r, key=k)) for q, a, r, k in
                kb.graph().execute(query, (json.dumps([q for q, _, _ in items]),))}
    subjects = {attempts[q][0] for q in held} - {None}
    train = [row for row in items if row[0] not in held and attempts[row[0]][0] not in subjects]
    if not held or not any(p for _, p, _ in train):
        return
    plan, observe = models(reader, train)
    for q, _, _ in items:
        if q not in held:
            continue
        anchor, key = attempts[q]
        text = exam.encode(q, reader)
        route, _ = plan(text)
        result = exam.follow(kb, anchor, route)
        if result.get("key"):
            _, case = check(kb, observe, text, anchor, route, result)
            if case.signals is not None:
                yield case.signals, exam.outcome(key, result) == "right"


def score(kb, folder, predictions, *, current=False, error_cost=1.0):
    """Compare the same saved plans before/after verification."""
    reader = exam.utter.Reader()
    with (folder/"train").open(encoding="utf8") as src:
        items = lessons(kb, list(map(json.loads, src)))
    policy = goal.calibrate(experience(kb, reader, items))
    examples = [(exam.encode(q, reader), p, a) for q, p, a in items]
    verify = goal.verifier(examples, policy=policy, error_cost=error_cost)
    counts = defaultdict(Counter)
    with (folder/"keys").open(encoding="utf8") as keys:
        for row, prediction in zip(map(json.loads, keys), predictions, strict=True):
            q = row["q"]
            if prediction["id"] != exam.digest(q):
                raise ValueError("wrong question or order")
            if not current and not row["steps"]:
                continue
            anchor = subject(exam.compose.answer(kb, q) or {}) if current else row["anchor"]
            path = tuple(prediction["aligned"])
            value = exam.follow(kb, anchor, path)
            final, decision = check(kb, verify, exam.encode(q, reader), anchor, path, value)
            c = counts[row["reading"]]
            c["before." + exam.outcome(row, value)] += 1
            c["after." + exam.outcome(row, final)] += 1
            c[decision.reason] += 1
    return dict(error_cost=error_cost, policy=policy and policy._asdict(), counts=counts)


def train(kb, subset=None, *, error_cost=1.0):
    reader = exam.utter.Reader()
    items = lessons(kb, subset)
    policy = goal.calibrate(experience(kb, reader, items))
    plan, verify = models(reader, items, policy, error_cost)

    def ask(q):
        text = exam.encode(q, reader)
        route, _ = plan(text)
        anchor = subject(exam.compose.answer(kb, q) or {}) if route else None
        candidate = exam.follow(kb, anchor, route)
        answer, decision = check(kb, verify, text, anchor, route, candidate)
        return dict(question=q, route=route, key=answer.get("key"), reason=decision.reason,
                    risk=decision.risk, error_cost=error_cost, tokens=decision.tokens,
                    signals=decision.signals and decision.signals._asdict(),
                    trials=[trial._asdict() for trial in decision.trials])

    return ask


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store")
    parser.add_argument("tokenizer")
    parser.add_argument("questions", nargs="*", help="default: one question per line on stdin")
    parser.add_argument("--train", type=Path, help="restrict lessons to an intent_exam train file")
    parser.add_argument("--score", type=Path, help="intent_exam folder, feed its predictions on stdin")
    parser.add_argument("--current", action="store_true", help="score from the current reader's subject")
    parser.add_argument("--error-cost", type=float, default=1.0,
                        help="cost of a wrong answer relative to withholding a correct one")
    args = parser.parse_args()
    if not 0 < args.error_cost < float("inf"):
        parser.error("--error-cost must be positive and finite")
    if (args.score and (args.train or args.questions)) or (args.current and not args.score):
        parser.error("use --score FOLDER [--current] separately from --train and questions")
    subset = None
    if args.train:
        with args.train.open(encoding="utf8") as src:
            subset = list(map(json.loads, src))
    with closing(exam.KB(args.store, args.tokenizer)) as kb:
        if args.score:
            stats = score(kb, args.score, map(json.loads, sys.stdin), current=args.current,
                          error_cost=args.error_cost)
            print(json.dumps(stats))
            sys.exit()
        ask = train(kb, subset, error_cost=args.error_cost)
        for q in args.questions or sys.stdin:
            if q.strip():
                print(json.dumps(ask(q.strip()), ensure_ascii=False), flush=True)
