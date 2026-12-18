"""Hold out complete paths. The predictor receives only lessons and plain questions."""
import argparse
from collections import Counter, defaultdict, namedtuple
from contextlib import closing, nullcontext
from functools import cache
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
FOLDS = 5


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


def dependencies(words, i, j):
    """Features for using both words, skipping the second, or skipping the first."""
    def shape(w):
        if w is not None:
            return w.pos, w.capital

    def lemma(w):
        return w.lemma if w is not None else None

    left, right = shape(words[i]), shape(words[j])
    a, b = lemma(words[i]), lemma(words[j])
    first, last = shape(words[i+1]), shape(words[j-1])
    features = [("pair", left, right), ("from", a, right), ("to", left, b),
                ("first", left, first, right), ("last", left, last, right),
                ("from_first", a, first, right), ("to_last", left, last, b)]
    return features, [("after", a, b)], [("before", a, b)]


def path(row):
    return tuple(f for f, _ in row["steps"])


def digest(q):
    return hashlib.sha256(q.encode()).hexdigest()


def normalized(q):
    return " ".join(q.casefold().split())


def split(lessons, exam, *, allow_seen_paths=False):
    questions = {normalized(row["q"]) for row in exam}
    anchors = {row["anchor"] for row in exam if row["anchor"] is not None}
    blocked = set() if allow_seen_paths else {path(row) for row in exam if len(path(row)) > 1}
    if len(questions) != len(exam) or not questions:
        raise ValueError("duplicate or empty exam")
    return [(row["q"], path(row)) for row in lessons if normalized(row["q"]) not in questions
            and row["anchor"] not in anchors and path(row) not in blocked]


def prepare(lessons, exam, out, allow_seen_paths=False):
    train = split(lessons, exam, allow_seen_paths=allow_seen_paths)
    original = set(map(path, lessons))
    known = {f for _, route in train for f in route}
    for row in exam:
        if row["steps"] and (row["anchor"] is None or any(v is None for _, v in row["steps"][:-1])):
            raise ValueError("unresolved subject in the exam")
        row.update(novel=path(row) not in original, unknown=bool(set(path(row)) - known))
    write_split(out, train, exam)


def fold(row):
    key = json.dumps(path(row)) if len(row["steps"]) > 1 else normalized(row["q"])
    return int(digest(key), 16) % FOLDS


def write_split(folder, train, exam):
    exam.sort(key=lambda row: digest(row["q"]))
    folder.mkdir()
    for name, rows in [("train", train), ("questions", [r["q"] for r in exam]), ("keys", exam)]:
        with (folder/name).open("x", encoding="utf8") as out:
            for item in rows:
                print(json.dumps(item, ensure_ascii=False), file=out)
        print(folder.name, name, len(rows), hashlib.sha256((folder/name).read_bytes()).hexdigest())


def single_steps(kb, folder, test):
    """Reuse the teacher's resolved dialogue turns and individual hop questions."""
    import session
    stage = "dialog-dev" if test else "dialog-fit"
    sources = [(stage, session.poured(kb, stage))]
    if test:
        sources.append(("dialogs-exam6", session.notebook(kb, folder/"dialogs-exam6.tsv")))
    for src, dialogs in sources:
        for dialog in dialogs:
            for t in dialog:
                if t["full"] and t["concept"]:
                    yield t["full"], t["subject"], t["concept"], src
    files = ["spent6", "spent7"] if test else [f"fit{i}" for i in range(2, 7)]
    for name in files:
        for t in compose.notebook(kb, folder/f"compose-{name}.tsv"):
            if t["hopq"]:
                subject = t["anchor"]
                for q, (f, dst) in zip(t["hopq"], t["steps"], strict=True):
                    yield q, subject, f, "hop"
                    subject = dst


def forms(kb, args):
    reader = utter.Reader()

    @cache
    def words(text):
        return encode(text, reader)

    def shapes(q, subject):
        # Filter by both signatures. A multiword title can contain common nouns.
        title = {w.lemma for w in words(kb.label(subject))} if subject is not None else set()
        raw = tuple(w.lemma for w in words(q) if not w.capital[1]
                    and w.form[1] != "_" and not w.form[1].isdigit())
        return raw, tuple(w for w in raw if w not in title)

    lessons = compose.poured(kb, "composition-fit")
    train = [(r["q"], path(r)) for r in lessons]
    subjects = {t["anchor"] for t in lessons}
    known = {f for _, route in train for f in route}
    blocked = {s for t in lessons + compose.poured(kb, "composition-dev")
               for s in shapes(t["q"], t["anchor"])}
    seen = {normalized(q) for q, _ in train}
    args.out.mkdir()
    for part in ("test", "dev"):
        rows, signatures = {}, set()
        for q, subject, f, src in single_steps(kb, args.folder, part == "test"):
            sig = shapes(q, subject)
            signatures.update(sig)
            if subject is None or subject in subjects or f not in known or normalized(q) in seen:
                continue
            if not sig[1] or blocked.intersection(sig):
                continue
            item = dict(q=q, relation=f, group=digest(json.dumps(sig[1])), source=src)
            if rows.setdefault(normalized(q), item)["relation"] != f:
                raise ValueError("ambiguous label for the same question")
        blocked.update(signatures)
        seen.update(rows)
        print(part, len({r["group"] for r in rows.values()}), "groups")
        write_split(args.out/part, train, list(rows.values()))


def compare(keys, baseline, trial, reading=None):
    """Paired accuracy, resampling whole paths or phrasings as units."""
    import numpy as np
    sources = defaultdict(Counter)
    groups = defaultdict(Counter)
    paired = Counter()
    for row, old, new in zip(keys, baseline, trial, strict=True):
        if not digest(row["q"]) == old["id"] == new["id"]:
            raise ValueError("wrong question or order")
        if "relation" in row:
            gold, family, source = [row["relation"]], row["group"], row["source"]
        else:
            family = path(row)
            gold, source = list(family), row["reading"]
        if reading is not None and source != reading:
            continue
        group = groups[family]
        group["total"] += 1
        pair = []
        for name, prediction in (("base", old), ("trial", new)):
            route = prediction["aligned"]
            verdict = "right" if route == gold else "wrong" if route else "abstain"
            group[name] += verdict == "right"
            sources[source][name + "." + verdict] += 1
            pair.append(verdict)
        paired["->".join(pair)] += 1
    if not groups:
        raise ValueError("empty comparison")
    scores = np.array([[g["base"], g["trial"]] for g in groups.values()])
    rates = scores / np.array([g["total"] for g in groups.values()])[:, None]
    delta = rates[:, 1] - rates[:, 0]
    rng = np.random.default_rng(20261213)
    interval = None
    if len(delta) > 1:
        draws = np.empty(10000)
        for block in np.split(draws, 100):
            block[:] = rng.choice(delta, size=(len(block), len(delta))).mean(axis=1)
        interval = np.quantile(draws, [0.025, 0.975]).tolist()
    return dict(total=sum(paired.values()), groups=len(groups), paired=paired, sources=sources,
                macro=dict(zip(("base", "trial"), rates.mean(axis=0).tolist())),
                difference=float(delta.mean()), interval=interval,
                improved=bool(interval and interval[0] > 0 and scores[:, 1].sum() > scores[:, 0].sum()))


def predict(args):
    reader = utter.Reader()
    with args.train.open(encoding="utf8") as src:
        lessons = [(encode(q, reader), steps) for q, steps in map(json.loads, src)]
    read = intent.fit(lessons, sentence, link_features=dependencies if args.dependencies else None)
    with args.trace.open("x", encoding="utf8") if args.trace else nullcontext() as log:
        for q in map(json.loads, sys.stdin):
            trace = [] if log else None
            route, control = read(encode(q, reader), trace=trace)
            if log:
                steps = [dict(token=i, relation=r, local=z, insertion_gain=g)
                         for r, (i, z, g) in zip(route, trace, strict=True)]
                print(json.dumps(dict(id=digest(q), steps=steps), ensure_ascii=False), file=log)
            print(json.dumps(dict(id=digest(q), aligned=route, positions=control), ensure_ascii=False))


def masked(kb, db, *, single=False):
    # Only the in-memory connection holds the intervention. By default
    # all values for one source and relation disappear together.
    url = (Path(kb.d) / "graph.sqlite").resolve().as_uri() + "?mode=ro"
    db.execute("attach database ? as original", (url,))
    column, match = (", key text", " and h.key=e.key") if single else ("", "")
    db.execute(f"create table hidden(src integer, concept text{column})")
    db.execute(f"""create temp view edge as select * from original.edge e
                  where not exists (select 1 from hidden h
                                    where h.src=e.src and h.concept=e.concept{match})""")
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
    folds = sub.add_parser("folds")
    phrasing = sub.add_parser("forms")
    run = sub.add_parser("predict")
    pair = sub.add_parser("compare")
    pair.add_argument("keys", type=Path)
    pair.add_argument("baseline", type=Path)
    score = sub.add_parser("score")
    for cmd in (setup, score, folds, phrasing):
        cmd.add_argument("store")
        cmd.add_argument("tokenizer")
    phrasing.add_argument("folder", type=Path)
    phrasing.add_argument("out", type=Path)
    folds.add_argument("out", type=Path)
    setup.add_argument("out", type=Path)
    setup.add_argument("files", nargs="+", type=Path)
    setup.add_argument("--allow-seen-paths", action="store_true",
                       help="secondary control only, still exclude exam questions and subjects")
    run.add_argument("train", type=Path)
    run.add_argument("--dependencies", action="store_true",
                     help="learn the links that complete a partially grounded path")
    run.add_argument("--trace", type=Path, help="write selected tokens and scores to a new JSONL file")
    pair.add_argument("--reading", help="restrict the comparison to one reading or source")
    score.add_argument("keys", type=Path)
    score.add_argument("--current", action="store_true", help="also run the existing reader")
    args = parser.parse_args()
    if args.mode == "predict":
        predict(args)
    elif args.mode == "compare":
        with args.keys.open(encoding="utf8") as keys, args.baseline.open(encoding="utf8") as before:
            result = compare(map(json.loads, keys), map(json.loads, before),
                             map(json.loads, sys.stdin), args.reading)
            print(json.dumps(result, indent=2, sort_keys=True))
    else:
        with closing(KB(args.store, args.tokenizer)) as kb:
            if args.mode == "folds":
                lessons = compose.poured(kb, "composition-fit")
                args.out.mkdir()
                for i in range(FOLDS):
                    prepare(lessons, [r for r in lessons if fold(r) == i], args.out / str(i))
            elif args.mode == "prepare":
                exam = [r for src in args.files for r in compose.notebook(kb, src)]
                prepare(compose.poured(kb, "composition-fit"), exam, args.out, args.allow_seen_paths)
            elif args.mode == "forms":
                forms(kb, args)
            else:
                with args.keys.open(encoding="utf8") as keys, closing(sqlite3.connect(":memory:", uri=True)) as db:
                    results = evaluate(kb, map(json.loads, keys), map(json.loads, sys.stdin), db, args.current)
                    print(json.dumps(summarize(results), indent=2, sort_keys=True))
