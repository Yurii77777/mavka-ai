"""Offline household experiment. No store, session log, network or private exam."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from playroom import Course, REFERENCE
from question import Reader, Task, encode, gate, nearest, slots, trained
from question_grade import Result, admission, comparison, grade, pairs, wilson_upper
from question_proof import Answer, documented, resolve
from reading import BUNDLED_TALK

DATA = HERE / "trials" / "household"


def rows(name):
    with (DATA / (name + ".jsonl")).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def require(value, reason):
    if not value:
        raise ValueError(reason)


def verify(manifest, base, required):
    seen = set()
    for line in (DATA / manifest).read_text().splitlines():
        digest, file = line.split()
        path = base / file
        require(path not in seen and sha256(path.read_bytes()).hexdigest() == digest, "changed " + file)
        seen.add(path)
    require(set(required) <= seen, "missing inputs in " + manifest)


def configuration():
    verify("COURSE.sha256", HERE.parent, (*REFERENCE, BUNDLED_TALK))
    config = json.loads((DATA / "trial.json").read_text(encoding="utf-8"))
    taxonomy = HERE / "lessons" / "object-taxa.jsonl"
    rule = config["exclusive"]
    require(taxonomy in REFERENCE and sha256(taxonomy.read_bytes()).hexdigest() == rule["course_sha256"],
            "rank contract is for a different snapshot")
    return rule, set(config["held_out"])


def inventory(course, text):
    """Coarse leakage check. Discard order, names, pronouns, particles and conjunctions."""
    book = course.reference
    tokens = course.uk.terms(text, any_case=True)
    spans = tuple(slots(book.names, book.targets, tokens))
    nouns = {j for span in spans for j in range(span.start, span.end)}
    lemmas, mask = set(), ["@"] * len(spans)
    for i, (keys, readings) in enumerate(tokens):
        if i in nouns or not keys[0][0].isalpha():
            continue
        lemmas.update(k for k, (pos, _, _), _ in readings
                      if pos in {"ADJF", "NOUN", "VERB", "INFN", "ADVB", "GRND", "PRTF"})
        if readings and readings[0][1][0] in {"PRCL", "NPRO", "CONJ"}:
            continue
        mask.append(readings[0][0] if readings and str(readings[0][1][0]) != "?" else keys[0])
    return tuple(sorted(mask)), lemmas, {s for p in spans for s in p.subjects}


def audit(course, rule, held):
    """Check the frozen partition and proof keys without running a predictor."""
    partitions = {"train": 4000, "cal": 400, "open": 400, "guard": 100}
    verify("SHA256", DATA, [DATA / "trial.json", *(DATA / (k + ".jsonl") for k in partitions)])
    relations = json.loads((DATA / "trial.json").read_text())["relations"]
    report = {}
    prior, vocabulary, families, texts, novel = set(), set(), set(), set(), set()
    for name, size in partitions.items():
        records = rows(name)
        require(len(records) == size, "wrong size")
        actions = Counter(r["key"][0] for r in records)
        expected = {"get": 4, "check": 4, "clarify": 1, "pass": 1}
        if name == "guard":
            require(actions == {"pass": size}, "guard composition")
        else:
            require(actions == {k: v * size // 10 for k, v in expected.items()}, "action balance")
        if name == "open":
            require(len({r["pair"] for r in records}) == 200 and len(list(pairs(records))) == 160,
                    "incomplete paired comparison")
            keys = Counter(r["expected"] for r in records if r["key"][0] == "check")
            require(keys == {"yes": 48, "no": 48, "?": 64}, "wrong verification mix")
            searches = Counter(records[i]["key"][2] for i, _ in pairs(records)
                               if records[i]["key"][0] == "get")
            require(searches == dict.fromkeys(relations, 20), "unbalanced retrieval pairs")
        current, groups, per_pair = defaultdict(set), set(), defaultdict(set)
        for row in records:
            text = row["text"]
            mask, words, names = inventory(course, text)
            task = Task(*row["key"])
            require(text not in texts and mask not in prior and row["family"] not in families, "overlap")
            texts.add(text)
            current[mask].add(row["family"])
            if "pair" in row:
                per_pair[row["pair"]].add(mask)
            groups.add(row["family"])
            if name in ("train", "cal"):
                require(not held.intersection(names | {task.subject, task.target}), "held name leaked")
                vocabulary.update(words)
            else:
                if "novel" in row:
                    require(row["novel"] in words - vocabulary and task.subject, "invalid new lemma")
                    novel.add(row["pair"])
                answer = resolve(course.reference, task, rule)
                require((answer.state, answer.evidence) == (row["expected"], tuple(row["proof"])),
                        "key does not agree with the frozen evidence")
        prior.update(current)
        families.update(groups)
        shared = sum(len(groups) > 1 for groups in current.values())
        require(name == "train" or shared == 0, "mask shared across assessment families")
        require(all(len(masks) == 2 for masks in per_pair.values()), "repeated form within a pair")
        report[name] = {"rows": size, "families": len(groups), "masks": len(current), "shared": shared}
    require(report["train"]["masks"] >= 800 and len(novel) >= 32, "insufficient variety")
    return dict(report, novel_pairs=len(novel))


def original(book, text):
    """Incumbent reference path only. It cannot derive a negative answer."""
    reading = book.read(text)
    if reading is None:
        return Result(Task("pass"), False)
    if not reading.subject:
        return Result(Task("clarify"), False)
    action, sign = ("check", 1) if reading.proposed else ("get", 0)
    task = Task(action, reading.subject, reading.concept, reading.proposed, sign)
    if reading.status == "answer":
        facts = tuple(f for f in reading.evidence if documented(f))
        return Result(task, True, Answer("yes" if reading.proposed else "get", facts))
    if reading.status == "tentative":
        return Result(task, True, Answer("tentative", reading.evidence))
    return Result(task, True)


def inputs(course, texts):
    book = course.reference
    return [encode(course.uk, book.names, book.targets, t) for t in texts]


def labelled(course, name):
    data = rows(name)
    return list(zip(inputs(course, (d["text"] for d in data)), (Task(*d["key"]) for d in data)))


def predict(book, rule, reader, policy, example):
    raw = reader.rank(example)
    accepted = policy.accepts(raw)
    answer = resolve(book, raw.task, rule) if accepted else Answer()
    return Result(raw.task, accepted, answer)


def fit(training, calibration, method):
    reader = Reader(training, method)
    policy = gate((reader.rank(x), y) for x, y in calibration)
    return reader, policy


def predictions(course, rule, reader, policy, examples):
    # All predictions are complete before the grader sees any keys.
    return [predict(course.reference, rule, reader, policy, x) for x in examples]


def assess(course, rule, held):
    data = rows("open") + rows("guard")
    train, calibration = labelled(course, "train"), labelled(course, "cal")
    examples = inputs(course, (r["text"] for r in data))
    old = grade(data, [original(course.reference, r["text"]) for r in data], held)
    del old["candidate"]
    report = {"A": dict(old)}
    for size in (500, 2000, 4000):
        scores, readings = [], []
        for method in (nearest, trained):
            reader, policy = fit(train[:size], calibration, method)
            guesses = predictions(course, rule, reader, policy, examples)
            readings.append(guesses)
            measured = []
            for guess, x, row in zip(guesses, examples, data, strict=True):
                available = any(x.bind(p) == Task(*row["key"]) for p in reader.patterns)
                measured.append(guess._replace(candidate=available))
            scores.append(grade(data, measured, held))
        delta = comparison(data, *readings)
        report[str(size)] = {"B": dict(scores[0]), "V": dict(scores[1]), "difference_95": delta}
    tests = admission(old, *scores, delta)
    return dict(report, upper_interference=wilson_upper(scores[1]["intrusions"], scores[1]["controls"]),
                criteria=tests, passed=all(tests.values()))


def partitions(records, masks, prefix):
    """Rotate whole families. Purge even identical bags of lemmas from earlier stages."""
    folds = [int(sha256((prefix + r["family"]).encode()).hexdigest()[:8], 16) % 5 for r in records]
    reserved = [{mask for j, mask in zip(folds, masks) if j == i} for i in range(5)]
    for i in range(5):
        control = (i + 1) % 5
        blocked = reserved[i] | reserved[control]
        yield ([n for n, mask in enumerate(masks) if mask not in blocked],
               [n for n, j in enumerate(folds) if j == control and masks[n] not in reserved[i]],
               [n for n, j in enumerate(folds) if j == i])


def develop(course, rule):
    """Only the teaching split. Alternate partitions estimate sensitivity, not new trials."""
    training, records = labelled(course, "train"), rows("train")
    masks = [inventory(course, r["text"])[0] for r in records]
    keys = []
    for _, gold in training:
        answer = resolve(course.reference, gold, rule)
        keys.append(dict(key=gold, expected=answer.state, proof=answer.evidence))
    report = {}
    methods = {"B": nearest, "V": trained}
    ablations = {"no_ending": ("ending",), "no_order": ("order", "side", "adjacent"),
                 "no_trigram": ("trigram",), "no_scope": ("local", "infix")}
    for prefix in ("", "first/", "second/"):
        splits = list(partitions(records, masks, prefix))
        for name in list(methods) + ([] if prefix else list(ablations)):
            remove = ablations.get(name, ())
            corpus = [(x._replace(vector=tuple(f for f in x.vector if f[0] not in remove)), task)
                      for x, task in training]
            counts = Counter()
            for train, cal, test in splits:
                reader, policy = fit([corpus[n] for n in train], [corpus[n] for n in cal],
                                     methods.get(name, trained))
                guesses = predictions(course, rule, reader, policy, (corpus[n][0] for n in test))
                counts.update(grade([keys[n] for n in test], guesses, ()))
            del counts["candidate"]
            report[prefix + name] = dict(counts)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "develop", "open", "predict"))
    args = parser.parse_args()
    rule, held = configuration()
    course = Course(talk=BUNDLED_TALK)
    if args.mode == "predict":
        reader, policy = fit(labelled(course, "train"), labelled(course, "cal"), trained)
        for line in sys.stdin:
            x, = inputs(course, [line.strip()])
            result = predict(course.reference, rule, reader, policy, x)
            answer = result.answer
            print(json.dumps(dict(task=result.task, accepted=result.accepted, state=answer.state,
                                  agrees=answer.agrees(result.task.sign), evidence=answer.evidence),
                             ensure_ascii=False), flush=True)
        return
    if args.mode == "develop":
        report = develop(course, rule)
    else:
        report = audit(course, rule, held)
        if args.mode == "open":
            report = assess(course, rule, held)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
