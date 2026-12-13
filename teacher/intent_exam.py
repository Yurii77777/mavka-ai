"""Hold out complete paths. The predictor receives only lessons and plain questions."""
import argparse
from collections import Counter, defaultdict, namedtuple
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kb")]
import compose
import intent
import mark
from kb import KB
from lang.uk import utter

Word = namedtuple("Word", "bias pos capital lemma form left right")


def encode(q, reader):
    # Use the existing tokenizer and morphological dictionary. A quoted
    # name is a single placeholder even if it contains a relation word.
    words = compose.TOK.findall(compose.QUOTED.sub(" _ ", q))
    readings = [reader.word(w, i == 0) for i, w in enumerate(words)]
    lemmas = [r[0][0] if r else w.lower() for r, w in zip(readings, words)]
    return [Word((), ("pos", r[0][1] if r else None), ("cap", bool(i and w[0].isupper())),
                 ("lemma", lemma), ("form", w.lower()), ("left", lemmas[i-1] if i else None, lemma),
                 ("right", lemma, lemmas[i+1] if i+1 < len(words) else None))
            for i, (w, r, lemma) in enumerate(zip(words, readings, lemmas))]


def sentence(text):
    return ([f for word in text for f in word]
            + [("head", text[0].lemma, word.lemma) for word in text]
            + [("pair", a.pos, b.pos) for a, b in zip(text, text[1:])])


def path(row):
    return tuple(f for f, _ in row["steps"])


def digest(q):
    return hashlib.sha256(q.encode()).hexdigest()


def split(lessons, exam, *, allow_seen_paths=False):
    def normalized(q):
        return " ".join(q.casefold().split())

    questions = {normalized(row["q"]) for row in exam}
    anchors = {row["anchor"] for row in exam if row["anchor"] is not None}
    blocked = set() if allow_seen_paths else {path(row) for row in exam if len(path(row)) > 1}
    if len(questions) != len(exam) or not questions:
        raise ValueError("duplicate or empty exam")
    return [(row["q"], path(row)) for row in lessons if normalized(row["q"]) not in questions
            and row["anchor"] not in anchors and path(row) not in blocked]


def prepare(kb, args):
    lessons = compose.poured(kb, "composition-fit")
    exam = [row for src in args.files for row in compose.notebook(kb, src)]
    train = split(lessons, exam, allow_seen_paths=args.allow_seen_paths)
    original = set(map(path, lessons))
    known = {f for _, route in train for f in route}
    for row in exam:
        if row["steps"] and (row["anchor"] is None or any(v is None for _, v in row["steps"][:-1])):
            raise ValueError("unresolved subject in the exam")
        row.update(novel=path(row) not in original, unknown=bool(set(path(row)) - known))
    exam.sort(key=lambda row: digest(row["q"]))
    args.out.mkdir()
    for name, rows in [("train", train), ("questions", [r["q"] for r in exam]), ("keys", exam)]:
        with (args.out/name).open("x", encoding="utf8") as out:
            for item in rows:
                print(json.dumps(item, ensure_ascii=False), file=out)
        print(name, len(rows), hashlib.sha256((args.out/name).read_bytes()).hexdigest())


def predict(args):
    reader = utter.Reader()
    with args.train.open(encoding="utf8") as src:
        lessons = [(encode(q, reader), steps) for q, steps in map(json.loads, src)]
    read = intent.fit(lessons, sentence)
    for q in map(json.loads, sys.stdin):
        route, control = read(encode(q, reader))
        print(json.dumps(dict(id=digest(q), aligned=route, positions=control), ensure_ascii=False))


def masked(kb, db):
    # Only the in-memory connection holds the intervention, one source and
    # relation at a time. All values for that pair disappear together.
    url = (Path(kb.d) / "graph.sqlite").resolve().as_uri() + "?mode=ro"
    db.execute("attach database ? as original", (url,))
    db.execute("create table hidden(src integer, concept text)")
    db.execute("""create temp view edge as select * from original.edge e
                  where not exists (select 1 from hidden h
                                    where h.src=e.src and h.concept=e.concept)""")
    return SimpleNamespace(graph=lambda: db, label=kb.label, name=kb.name,
                           concept_types=kb.concept_types)


def follow(kb, anchor, route):
    if anchor is None or not route:
        return {}
    return compose.chain(kb, dict(anchors=[anchor], hops=route))


def outcome(row, result):
    answer = result.get("key")
    if row["reading"] == "unsupported":
        return "wrong" if answer else "abstain"
    return "right" if mark.right(answer, row["key"]) else "wrong" if answer else "abstain"


def evaluate(kb, keys, predictions, db, current):
    cut = masked(kb, db)
    for row, prediction in zip(keys, predictions, strict=True):
        if prediction.pop("id") != digest(row["q"]) or set(prediction) != {"aligned", "positions"}:
            raise ValueError("wrong question or order")
        gold = path(row)
        result = dict(row=row, routes=prediction, graph={}, missing={}, live={})
        if gold and row["anchor"] is not None:
            tried = {name: follow(kb, row["anchor"], route)
                     for name, route in dict(prediction, gold=gold).items()}
            for name, r in tried.items():
                result["graph"][name] = (outcome(row, r), compose.exact(row, r))
            if len(gold) > 1 and result["graph"]["gold"] == ("right", True):
                db.execute("delete from hidden")
                db.execute("insert into hidden values (?,?)",
                           (tried["gold"]["chain"][-1]["thing"], gold[-1]))
                if not follow(cut, row["anchor"], gold).get("key"):
                    result["missing"] = {name: outcome(row, follow(cut, row["anchor"], route))
                                         for name, route in prediction.items()}
        if current:
            base = compose.answer(kb, row["q"]) or {}
            trace = base.get("chain") or (base.get("stopped") or {}).get("trace")
            anchor = trace[0]["thing"] if trace else base.get("thing")
            shadow = follow(kb, anchor, prediction["aligned"])
            result["live"] = dict(compose=outcome(row, base), shadow=outcome(row, shadow))
        yield result


def summarize(results):
    counts = defaultdict(Counter)
    families = defaultdict(Counter)
    for item in results:
        row = item["row"]
        group, gold = row["reading"], path(row)
        c = counts[group]
        c["total"] += 1
        c["unknown"] += row["unknown"]
        routes = {k: tuple(v) for k, v in item["routes"].items()}
        c["wins"] += routes["aligned"] == gold != routes["positions"]
        c["losses"] += routes["positions"] == gold != routes["aligned"]
        if group == "chain":
            families[gold]["n"] += 1
            c["novel"] += row["novel"]
        for name, route in routes.items():
            c[name + ".exact"] += route == gold
            if gold:
                c[name + ".abstain"] += not route
                c[name + ".last"] += route[-1:] == gold[-1:]
                c[name + ".early"] += 0 < len(route) < len(gold) and route == gold[:len(route)]
                c[name + ".late"] += len(route) > len(gold) and route[:len(gold)] == gold
            if group == "chain":
                families[gold][name] += route == gold
                c[name + ".novel"] += row["novel"] and route == gold
        for name, (verdict, exact) in item["graph"].items():
            graph = counts[group + ".graph"]
            graph[name + "." + verdict] += 1
            graph[name + ".trace"] += exact
            graph[name + ".trace_right"] += exact and verdict == "right"
            route = routes.get(name, gold)
            if 0 < len(route) < len(gold) and route == gold[:len(route)]:
                graph[name + ".early_wrong"] += verdict == "wrong"
        for mode in ("missing", "live"):
            for name, verdict in item[mode].items():
                counts[group + "." + mode][name + "." + verdict] += 1
        if item["live"]:
            live = item["live"]
            counts[group + ".paired"][live["compose"] + "->" + live["shadow"]] += 1
    if families:
        counts["chain"]["paths"] = len(families)
        for name in ("aligned", "positions"):
            mean = sum(c[name]/c["n"] for c in families.values()) / len(families)
            counts["chain"][name + ".macro"] = round(mean, 6)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    setup = sub.add_parser("prepare")
    run = sub.add_parser("predict")
    score = sub.add_parser("score")
    for cmd in (setup, score):
        cmd.add_argument("store")
        cmd.add_argument("tokenizer")
    setup.add_argument("out", type=Path)
    setup.add_argument("files", nargs="+", type=Path)
    setup.add_argument("--allow-seen-paths", action="store_true",
                       help="secondary control only, still exclude exam questions and subjects")
    run.add_argument("train", type=Path)
    score.add_argument("keys", type=Path)
    score.add_argument("--current", action="store_true", help="also run the existing reader")
    args = parser.parse_args()
    if args.mode == "predict":
        predict(args)
    else:
        with closing(KB(args.store, args.tokenizer)) as kb:
            if args.mode == "prepare":
                prepare(kb, args)
            else:
                with args.keys.open(encoding="utf8") as keys, closing(sqlite3.connect(":memory:", uri=True)) as db:
                    results = evaluate(kb, map(json.loads, keys), map(json.loads, sys.stdin), db, args.current)
                    print(json.dumps(summarize(results), indent=2, sort_keys=True))
