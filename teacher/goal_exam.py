"""Ask the experimental path reader and check its actual result (read-only)."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing, ExitStack
from functools import cache, lru_cache
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import intent_exam as exam
import common
import contrast
import goal
import ground
import intent
import resolve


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


def interventions(kb, db):
    """Hide one observed fact on a private connection. A lost proof is unknown."""
    masked = exam.masked(kb, db, single=True)

    def outcome(result):
        if not result.get("chain"):
            return None
        last = result["chain"][-1]
        return (last["dst"], None if last["dst"] is not None else last["key"])

    def at(anchor):
        def distinguish(reference, rival):
            edges = dict.fromkeys((s["thing"], s["concept"], s["key"])
                                  for path in (reference, rival)
                                  for s in exam.follow(kb, anchor, path).get("chain", ()))
            for edge in edges:
                db.execute("delete from hidden")
                db.execute("insert into hidden values (?,?,?)", edge)
                left = outcome(exam.follow(masked, anchor, reference))
                right = outcome(exam.follow(masked, anchor, rival))
                if left != right:
                    return contrast.Witness(edge, left, right)

        return distinguish

    return at


def check(kb, verify, text, anchor, route, result, *, changes=None):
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
    extra = dict(distinguish=changes(anchor)) if changes else {}
    decision = verify(text, actions, attributes(kb, chain[-1]["dst"]), current["key"], execute, **extra)
    return (current if decision.reason == "accept" else {}), decision


def attempt(kb, verify, text, anchor, route, changes, inspect, clarification=None):
    if inspect and not route:
        return {}, {}, goal.Decision("no_plan"), None
    if inspect and anchor is None:
        reason = "clarify" if clarification and not clarification["answered"] else "unresolved_subject"
        return {}, {}, goal.Decision(reason), None
    candidate = exam.follow(kb, anchor, route)
    gap = resolve.obstacle(kb, candidate) if inspect else None
    if gap:
        return candidate, {}, goal.Decision("evidence_gap"), gap
    final, decision = check(kb, verify, text, anchor, route, candidate, changes=changes)
    return candidate, final, decision, None


def subject(answer):
    trace = answer.get("chain") or (answer.get("stopped") or {}).get("trace")
    return trace[0]["thing"] if trace else answer.get("thing")


def descriptions(reader):
    @lru_cache(maxsize=32768)
    def lemma(word):
        readings = reader.word(word, False)
        return readings[0][0] if readings else word.casefold()

    def quotes(question):
        return (m[0] for m in exam.compose.QUOTED.finditer(question))

    return ground.encoder(common.WORD.findall, quotes, lemma)


def candidates(kb, reader):
    describe = descriptions(reader)

    def options(question, prior):
        titles, _ = kb.title_candidates(kb.qterms(question))
        pool = dict.fromkeys(titles)
        if prior is not None:
            pool[prior] = None
        return describe(question, {a: (kb.name(a), kb.label(a)) for a in pool})

    return options


def subjects(kb, items):
    query = """select q, anchor from composition where stage='composition-fit'
               and q in (select value from json_each(?)) order by eid"""
    selected = json.dumps([q for q, _, _ in items])
    return list(kb.graph().execute(query, (selected,)))


def subject_model(kb, items, options, saved=None):
    """Use only the selected lessons. Keep the live reader's first choice as a rival."""
    labels = subjects(kb, items)
    signature = exam.digest(json.dumps(labels))
    if saved is not None:
        if not isinstance(saved, dict) or "weights" not in saved:
            raise ValueError("expected a subject model from --fit-ground")
        if saved.get("lessons") != signature:
            raise ValueError("subject model fitted on different lessons")
        return saved

    def examples():
        for q, target in labels:
            prior = subject(exam.compose.answer(kb, q) or {})
            yield from ground.examples(options(q, prior), prior, target)

    return dict(lessons=signature, weights=ground.fit(examples()))


def grounding(kb, reader, items, error_cost, saved=None):
    options = candidates(kb, reader)
    weights = subject_model(kb, items, options, saved)["weights"]

    def choose(question, prior):
        rivals = ground.alternatives(options(question, prior), prior)
        return ground.choose(weights, rivals, error_cost)

    return choose


def start(kb, question, choose):
    prior = subject(exam.compose.answer(kb, question) or {})
    choice = choose(question, prior) if choose else None
    return prior, choice.subject if choice else prior, choice


def features(reader, items):
    examples = [(exam.encode(q, reader), p, a) for q, p, a in items]
    routes = [(t, p) for t, p, _ in examples]
    return examples, intent.lexical(routes), goal.forecast(routes)


def models(reader, items, policy=None, error_cost=1.0, *, preference=None, prepared=None):
    examples, lexicon, estimate = prepared or features(reader, items)
    routes = [(t, p) for t, p, _ in examples]
    plan = intent.fit(routes, exam.sentence, link_features=exam.dependencies, lexicon=lexicon)
    verify = goal.verifier(examples, lexicon=lexicon, policy=policy, error_cost=error_cost,
                           estimate=estimate, compete=contrast.challenger(lexicon, preference))
    return plan, verify


def experience(kb, reader, items, *, on_reference=None):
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
    query = """select q, anchor, reading, key, steps from composition
               where stage='composition-fit' and q in (select value from json_each(?))"""
    attempts = {q: (a, dict(reading=r, key=k, anchor=a, steps=json.loads(s))) for q, a, r, k, s in
                kb.graph().execute(query, (json.dumps([q for q, _, _ in items]),))}
    subjects = {attempts[q][0] for q in held} - {None}
    train = [row for row in items if row[0] not in held and attempts[row[0]][0] not in subjects]
    if not held or not any(p for _, p, _ in train):
        return
    prepared = features(reader, train)
    plan, observe = models(reader, train, prepared=prepared)
    for q, path, _ in items:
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
        if on_reference and path:
            ref = exam.follow(kb, anchor, path)
            if exam.outcome(key, ref) == "right" and exam.compose.exact(key, ref):
                on_reference(prepared[1], prepared[2], text, path, anchor)


def policies(kb, reader, items, changes):
    groups = []

    def collect(lexicon, estimate, text, path, anchor):
        @cache
        def execute(route):
            return exam.follow(kb, anchor, route).get("key") or None

        groups.append(contrast.examples(lexicon, estimate, text, path, execute, changes(anchor)))

    observations = experience(kb, reader, items, on_reference=collect if changes else None)
    policy = goal.calibrate(observations)
    return policy, contrast.calibrate(groups)


def score(kb, folder, predictions, *, current=False, error_cost=1.0, changes=None,
          ground_subject=False, subject_weights=None, resolve_subject=False):
    """Compare the same saved plans before/after verification."""
    if resolve_subject and (ground_subject or subject_weights is not None):
        raise ValueError("incompatible subject models")
    reader = exam.utter.Reader()
    with (folder/"train").open(encoding="utf8") as src:
        items = lessons(kb, list(map(json.loads, src)))
    policy, preference = policies(kb, reader, items, changes)
    choose = (grounding(kb, reader, items, error_cost, subject_weights)
              if ground_subject or subject_weights is not None else None)
    interpret = (resolve.resolver(kb, descriptions(reader), items, subjects(kb, items), error_cost)
                 if resolve_subject else None)
    current = current or choose is not None or interpret is not None
    examples, lexicon, estimate = features(reader, items)
    verify = goal.verifier(examples, policy=policy, error_cost=error_cost, lexicon=lexicon,
                           estimate=estimate, compete=contrast.challenger(lexicon, preference))
    counts = defaultdict(Counter)
    with (folder/"keys").open(encoding="utf8") as keys:
        for row, prediction in zip(map(json.loads, keys), predictions, strict=True):
            q = row["q"]
            if prediction["id"] != exam.digest(q):
                raise ValueError("wrong question or order")
            if not current and not row["steps"]:
                continue
            path = tuple(prediction["aligned"])
            if interpret:
                anchor = interpret(q, path)[0] if path else None
            elif current:
                prior, anchor, _ = start(kb, q, choose) if path else (None, None, None)
            else:
                anchor = row["anchor"]
            text = exam.encode(q, reader)
            value, final, decision, _ = attempt(kb, verify, text, anchor, path, changes, resolve_subject)
            c = counts[row["reading"]]
            c["before." + exam.outcome(row, value)] += 1
            after = exam.outcome(row, final)
            c["after." + after] += 1
            if interpret:
                c["after.exact"] += int(after == "right" and exam.compose.exact(row, final))
            elif choose:
                old = final
                if prior != anchor:
                    c["changed_subject"] += 1
                    old, _ = check(kb, verify, text, prior, path, exam.follow(kb, prior, path),
                                   changes=changes)
                original = exam.outcome(row, old)
                c["prior." + original] += 1
                was = original == "right" and exam.compose.exact(row, old)
                now = after == "right" and exam.compose.exact(row, final)
                c["prior.exact"] += int(was)
                c["after.exact"] += int(now)
                c["gained"] += int(now and not was)
                c["lost"] += int(was and not now)
            c[decision.reason] += 1
            if decision.challenges:
                c["challenged"] += 1
    stats = dict(error_cost=error_cost, policy=policy and policy._asdict(), counts=counts)
    if changes:
        stats["preference"] = preference and preference._asdict()
    return stats


def train(kb, subset=None, *, error_cost=1.0, changes=None, ground_subject=False, subject_weights=None,
          resolve_subject=False, ask_cost=None, reliability=1., corruption=0.):
    if resolve_subject and (ground_subject or subject_weights is not None):
        raise ValueError("incompatible subject models")
    if ask_cost is not None and not (resolve_subject and 0 <= ask_cost < float("inf") and 0 <= reliability <= 1):
        raise ValueError("clarification requires resolution, a finite nonnegative price and reliability in [0,1]")
    if corruption and (ask_cost is None or not 0 <= corruption <= 1):
        raise ValueError("corruption requires clarification and a fraction in [0,1]")
    reader = exam.utter.Reader()
    items = lessons(kb, subset)
    policy, preference = policies(kb, reader, items, changes)
    plan, verify = models(reader, items, policy, error_cost, preference=preference)
    choose = (grounding(kb, reader, items, error_cost, subject_weights)
              if ground_subject or subject_weights is not None else None)

    interpret = (resolve.resolver(kb, descriptions(reader), items, subjects(kb, items), error_cost,
                                  ask_cost, reliability, corruption) if resolve_subject else None)

    def ask(q, *, reply=None):
        text = exam.encode(q, reader)
        route, _ = plan(text)
        extra = {}

        # The price of asking depends on what a reply could establish.
        # Never reuse a proof, including a failed proof, across questions.
        @cache
        def evaluate(a):
            return attempt(kb, verify, text, a, route, changes, resolve_subject, extra.get("clarification"))

        if interpret:
            anchor, extra = (interpret(q, route, reply, can_answer=lambda a: bool(evaluate(a)[1]))
                             if route else (None, {}))
        else:
            prior, anchor, choice = start(kb, q, choose) if route else (None, None, None)
        _, answer, decision, gap = evaluate(anchor)
        if interpret:
            extra.update(anchor=anchor, name=kb.name(anchor) if anchor is not None else None,
                         proof=answer.get("chain"))
            if gap:
                extra["gap"] = gap
        elif choose:
            extra.update(prior=prior, anchor=anchor, grounding=choice and choice._asdict(),
                         prior_name=kb.name(prior) if prior is not None else None,
                         name=kb.name(anchor) if anchor is not None else None, proof=answer.get("chain"))
        if changes:
            extra["base_risk"] = policy.risk(decision.signals) if policy and decision.signals else None
            extra["contrast_ready"] = preference is not None
            extra["challenges"] = [
                dict(c._asdict(), witnesses=[dict(path=p, **w._asdict()) for p, w in c.witnesses])
                for c in decision.challenges]
        return dict(question=q, route=route, key=answer.get("key"), reason=decision.reason,
                    risk=decision.risk, error_cost=error_cost, tokens=decision.tokens,
                    signals=decision.signals and decision.signals._asdict(),
                    trials=[trial._asdict() for trial in decision.trials], **extra)

    return ask


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store")
    parser.add_argument("tokenizer")
    parser.add_argument("questions", nargs="*", help="default: one question per line on stdin")
    parser.add_argument("--train", type=Path, help="restrict lessons to an intent_exam train file")
    parser.add_argument("--score", type=Path, help="intent_exam folder, feed its predictions on stdin")
    parser.add_argument("--current", action="store_true", help="score from the current reader's subject")
    parser.add_argument("--ground", action="store_true",
                        help="compare subject names before execution (implies --current for scoring)")
    parser.add_argument("--fit-ground", action="store_true", help="print fitted subject weights and exit")
    parser.add_argument("--ground-model", type=Path, help="reuse --fit-ground output (implies --ground)")
    parser.add_argument("--resolve", action="store_true", help="estimate subject before reading answer edges")
    parser.add_argument("--ask-cost", type=float, help="allow a clarification at this cost per offered option")
    parser.add_argument("--reply-risk", type=float, default=0.,
                        help="allow this fraction of arbitrary replies when valuing clarification")
    parser.add_argument("--reply", help="reply to a clarification for the single question on this command line")
    parser.add_argument("--contrast", action="store_true", help="challenge coincident results by hiding one fact")
    parser.add_argument("--error-cost", type=float, default=1.0,
                        help="cost of a wrong answer relative to withholding a correct one")
    args = parser.parse_args()
    if not 0 < args.error_cost < float("inf"):
        parser.error("--error-cost must be positive and finite")
    if args.resolve and (args.ground or args.ground_model or args.fit_ground):
        parser.error("choose either --resolve or a ground model")
    if args.ask_cost is not None and (not args.resolve or args.score or not 0 <= args.ask_cost < float("inf")):
        parser.error("--ask-cost requires --resolve, a finite nonnegative cost and ordinary questions")
    if args.reply_risk and (args.ask_cost is None or not 0 <= args.reply_risk <= 1):
        parser.error("--reply-risk requires --ask-cost and a fraction in [0,1]")
    if args.reply is not None and (args.ask_cost is None or len(args.questions) != 1):
        parser.error("--reply requires --ask-cost and one question")
    if (args.score and (args.train or args.questions)) or (args.current and not args.score):
        parser.error("use --score FOLDER [--current] separately from --train and questions")
    if args.fit_ground and (args.score or args.questions or args.ground or args.ground_model or args.contrast):
        parser.error("use --fit-ground with only the store, tokenizer and optional --train")
    subset = None
    if args.train:
        with args.train.open(encoding="utf8") as src:
            subset = list(map(json.loads, src))
    with ExitStack() as stack:
        kb = stack.enter_context(closing(exam.KB(args.store, args.tokenizer)))
        if args.fit_ground:
            options = candidates(kb, exam.utter.Reader())
            print(json.dumps(subject_model(kb, lessons(kb, subset), options)))
            sys.exit()
        saved = json.loads(args.ground_model.read_text(encoding="utf8")) if args.ground_model else None
        if args.ground_model and not isinstance(saved, dict):
            parser.error("expected a subject model from --fit-ground")
        settings = dict(error_cost=args.error_cost, ground_subject=args.ground, subject_weights=saved,
                        resolve_subject=args.resolve)
        changes = None
        if args.contrast:
            db = stack.enter_context(closing(sqlite3.connect(":memory:", uri=True)))
            changes = interventions(kb, db)
        if args.score:
            stats = score(kb, args.score, map(json.loads, sys.stdin), current=args.current,
                          changes=changes, **settings)
            print(json.dumps(stats))
            sys.exit()
        ask = train(kb, subset, changes=changes, ask_cost=args.ask_cost,
                    corruption=args.reply_risk, **settings)
        for q in args.questions or sys.stdin:
            if q.strip():
                print(json.dumps(ask(q.strip(), reply=args.reply), ensure_ascii=False), flush=True)
