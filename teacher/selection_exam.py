"""Run the offline selection trial. No chat, storage or closed test interface."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import question_exam as first
from question import Task, nearest, trained
from question_exam import BUNDLED_TALK, Course, configuration, inputs, inventory, require
from question_grade import pairs, Result
from question_proof import Answer, resolve
import selection
from selection_data import DATA, load
from selection_grade import control_counts, families, score


def verified_path(directory, name):
    path = directory / (name + ".jsonl")
    expected = json.loads((DATA / "inputs.json").read_text(encoding="utf-8"))
    require(sha256(path.read_bytes()).hexdigest() == expected[name], "changed " + name)
    return path


def read(directory, name):
    with verified_path(directory, name).open(encoding="utf-8") as stream:
        return list(map(json.loads, stream))


def material(course, directory, rule, held):
    """Check eligibility and separation without fitting or scoring any reader."""
    forums = load(verified_path(directory, "discussions"))
    exam = read(directory, "independent")
    probe = read(directory, "probe")
    original = {k: first.rows(k) for k in ("train", "cal", "open", "guard")}
    first.verify("SHA256", first.DATA, [first.DATA / "trial.json",
                                       *(first.DATA / (k + ".jsonl") for k in original)])
    seen, words = set(), set()
    for split, examples in original.items():
        for row in examples:
            mask, lexicon, _ = inventory(course, row["text"])
            seen.add(mask)
            if split in ("train", "cal"):
                words.update(lexicon)

    def check(row, learn=False):
        mask, lexicon, mentions = inventory(course, row["text"])
        require(mask not in seen, "repeated content mask")
        seen.add(mask)
        if learn:
            require(not mentions.intersection(held), "held name in forum lessons")
            words.update(lexicon)
        if row.get("novel"):
            require(row["novel"] in lexicon - words and row["novel"] in mask
                    and row["key"][1], "invalid novel lemma")
        # Exact overlap uses the first-reading mask. The sensitivity check
        # uses content lemmas only, including alternative morphological readings.
        return lexicon, bool(mentions)

    info = {}
    for tag, minimum in (("train", 500), ("cal", 80)):
        forum = forums[tag]
        require(len(forum) >= minimum, "insufficient conversations")
        info[tag] = dict(added=len(forum), named=sum(check(r, True)[1] for r in forum))
    require(len(forums["guard"]) == 100, "wrong control count")
    records = exam + [dict(r, control="forum") for r in forums["guard"]]
    require(Counter(r["key"][0] for r in exam) == {"get": 160, "check": 160, "clarify": 40, "pass": 40},
            "wrong task mix")
    for row in exam:
        task = Task(*row["key"])
        answer = resolve(course.reference, task, rule)
        require((answer.state, answer.evidence) == (row["expected"], tuple(row["proof"])),
                "incorrect proof or answer")
        if not row["key"][1]:
            require(row["control"] == task.action and task == Task(task.action)
                    and "pair" not in row and "family" not in row, "bad control")
        else:
            require(row.get("pair") and row.get("frame") and "control" not in row,
                    "incomplete information task")
    content, named = zip(*(check(row) for row in records))
    info["named_controls"] = control_counts(records, named)
    for r in probe:
        require(check(r)[1] and type(r["scope"]) is bool, "bad scope probe")
    require(Counter(r["scope"] for r in probe) == {False: 4, True: 4}, "bad probe composition")
    info["named_probe"] = dict(in_scope=4, other=4)

    def goals(data):
        return Counter((tuple(data[i]["key"]), data[i]["expected"], tuple(data[i]["proof"]))
                       for i, _ in pairs(data))

    require(goals(records) == goals(original["open"]), "changed semantic tasks or proofs")
    require(sum(bool(r["key"][1]) for r in records) == 320, "incomplete pairs")
    for i, j in pairs(records):
        require(records[i]["frame"] != records[j]["frame"], "same construction within a pair")
    info["novel"] = sum(bool(records[i].get("novel") or records[j].get("novel"))
                        for i, j in pairs(records))
    grouped, info["families"] = families(records)
    coarse, info["coarse"] = families(records, content)
    require(info["families"]["groups"] >= 120 and info["novel"] >= 32, "insufficient variety")
    return info, forums, grouped, coarse, named, probe


def paired_inputs(course, data):
    examples = inputs(course, (r["text"] for r in data))
    return [(x, Task(*r["key"])) for x, r in zip(examples, data, strict=True)]


def available_controls(patterns, examples, records):
    """A recognised name can still be ambiguous or in an unusable position."""
    tagged = [p for p in patterns if p.subject >= 0]
    counts = Counter()
    for x, row in zip(examples, records, strict=True):
        if "control" in row:
            counts[row["control"]] += any(x.bind(p) is not None for p in tagged)
    return counts


def assess(course, rule, held, bundle):
    info, forums, records, coarse, named, probe = bundle
    book = course.reference
    base = first.labelled(course, "train"), first.labelled(course, "cal")
    added = [old + paired_inputs(course, forums[tag]) for old, tag in zip(base, ("train", "cal"))]
    exam = inputs(course, (r["text"] for r in records))
    natural = inputs(course, (r["text"] for r in probe))
    guesses = {"A": [first.original(book, r["text"]) for r in records]}
    diagnostic, ties, available = {}, {}, {}
    for name, data, method, changed in (
        ("B_original", added, nearest, False),
        ("B", added, nearest, True),
        ("V_base", base, trained, False),
        ("V", added, trained, False),
        ("G_base", base, trained, True),
        ("G", added, trained, True),
    ):
        if changed:
            reader, policy = selection.fit(*data, search=method is nearest)
            examples = [selection.relative(x) for x in exam]
            extras = [selection.relative(x) for x in natural]
        else:
            reader, policy = first.fit(*data, method)
            examples, extras = exam, natural
        routes = [reader.rank(x) for x in extras]
        accepted = [policy.accepts(z) for z in routes]
        for scope, key in ((True, "in_scope"), (False, "other")):
            group = [i for i, r in enumerate(probe) if r["scope"] == scope]
            diagnostic.setdefault(name, {})[key] = dict(
                total=len(group), proposed=sum(bool(routes[i].task.subject) for i in group),
                accepted=sum(accepted[i] for i in group))

        ranked = [reader.rank(x) for x in examples]
        decisions = [policy.accepts(z) for z in ranked]
        answers = [resolve(book, z.task, rule) if ok else Answer()
                   for z, ok in zip(ranked, decisions, strict=True)]
        # Keys only enter after every decision made with this reader. With a
        # reachable gold candidate, empty signals mean a numerical tie.
        ties[name] = {i for i, z in enumerate(ranked) if not z.signals}
        guesses[name] = [
            Result(z.task, ok, a, any(x.bind(p) == Task(*r["key"]) for p in reader.patterns))
            for x, r, z, ok, a in zip(examples, records, ranked, decisions, answers, strict=True)
        ]
        available[name] = available_controls(reader.patterns, examples, records)
        print(name, "complete", file=sys.stderr, flush=True)
    return dict(design=info, probe=diagnostic, available_controls=available,
                **score(records, coarse, held, named, guesses, ties))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "open"))
    parser.add_argument("directory", type=Path, help="isolated public trial packet")
    args = parser.parse_args()
    rule, held = configuration()
    course = Course(talk=BUNDLED_TALK)
    bundle = material(course, args.directory, rule, held)
    report = bundle[0] if args.mode == "audit" else assess(course, rule, held, bundle)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
