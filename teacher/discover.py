"""Infer one concept per source field from a reference witness. Read-only experiment."""
import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kb"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bonds
import disk
import typed


def test_subject(subject):
    return hashlib.blake2b(subject.encode(), digest_size=1).digest()[0] % 4 == 0


@dataclass
class Evidence:
    compared: int = 0
    matched: int = 0
    examples: set = field(default_factory=set)

    def add(self, value, match):
        self.compared += 1
        if match:
            self.matched += 1
            if len(self.examples) < 10:
                self.examples.add(value)


def references(db, witness, names=()):
    # Only the reference witness. No graph scores or claims from the hidden source.
    refs = defaultdict(dict)
    sql = """select thing, concept, held{extra} from claim where witness=? and sign=1
             and valid_from is null and valid_to is null and held is not null"""
    sql = sql.format(extra=", obj" if names else "")
    for thing, concept, held, *obj in db.execute(sql, (witness,)):
        if concept in names:
            held = (obj[0], held)
        refs[thing].setdefault(sys.intern(concept), set()).add(held)
    return refs


def records(path):
    with open(path, encoding="utf8") as stream:
        for n, line in enumerate(stream, 1):
            event = json.loads(line)
            if event["op"] != "assert":
                raise ValueError(f"{path}:{n} needs an assert-only snapshot")
            yield event["record"]


class Challenges:
    """Look for a stable rival or a failing prediction within a reference card type."""
    def __init__(self, contexts):
        self.contexts = contexts
        self.train = defaultdict(Evidence)
        self.test = defaultdict(Evidence)
        self.examples = {}

    def observe(self, subject, prop, concept, value, answers, match, held_out):
        context = self.contexts.get(subject)
        if not context:
            return
        key = ((prop, context), concept)
        sample = self.test if held_out else self.train
        sample[key].add(value, match)
        if not held_out:
            if (key, match) not in self.examples:
                self.examples[key, match] = (subject, value, sorted(answers, key=str))

    def review(self, predictions, out):
        local = predict({group for group, _ in self.train}, self.train)
        result = predictions.copy()
        print("field", "context", "global", "global_train", "reason", "concept", "train", "test",
              "subject", "value", "reference", sep="\t", file=out)
        for group, (winner, strong, _) in local.items():
            prop, context = group
            leader, _, second = predictions[prop]
            base = self.train.get((group, leader), Evidence())
            if strong and winner != leader:
                reason, concept = "rival", winner
            elif base.compared >= 30 and base.matched * 2 < base.compared:
                reason, concept = "disagreement", leader
            else:
                continue
            result[prop] = (leader, False, second)
            key = (group, concept)
            a, b = self.train[key], self.test.get(key, Evidence())
            example = self.examples[key, reason == "rival"]
            print(prop, context, leader, f"{base.matched}/{base.compared}", reason, concept,
                  f"{a.matched}/{a.compared}",
                  f"{b.matched}/{b.compared}", *example[:2], json.dumps(example[2], ensure_ascii=False),
                  sep="\t", file=out)
        return result


def measure(rows, card, refs, kinds, challenges=None, identity=None):
    train, test = defaultdict(Evidence), defaultdict(Evidence)
    seen = defaultdict(set)
    totals = defaultdict(int)
    for row in rows:
        if row["type"] != "field" or row["card"] != card:
            continue
        subject, prop = row["thing"], row["field"]
        # One vote per subject per field, even if the input repeats a cell.
        if subject in seen[prop]:
            continue
        seen[prop].add(subject)
        sample = test if test_subject(subject) else train
        totals[prop] += 1
        values, first = {}, {}
        for concept, answers in refs.get(subject, {}).items():
            kind = kinds.get(concept)
            if not kind:
                continue
            if kind not in values:
                items = bonds.takes(row["values"], kind, False)
                first[kind] = items[0][0] if items else None
                values[kind] = (typed.held(items[0][0], kind)
                                if items and items[0][0].get("thing") != subject else None)
            if values[kind] is not None:
                if identity is not None and kind == "name":
                    match = identity.compare(first[kind], answers)
                    if match is None:
                        continue
                else:
                    match = values[kind] in answers
                sample[prop, concept].add(values[kind], match)
                if challenges is not None:
                    challenges.observe(subject, prop, concept, values[kind], answers, match, sample is test)
    return totals, train, test


def predict(totals, train):
    ranking = defaultdict(list)
    for (prop, concept), ev in train.items():
        ranking[prop].append((ev.matched, concept))
    result = {}
    for prop in sorted(totals):
        best = sorted(ranking[prop], reverse=True)
        if not best:
            continue
        hits, concept = best[0]
        second = best[1][0] if len(best) > 1 else 0
        ev = train[prop, concept]
        accepted = (hits >= 30 and len(ev.examples) >= 10 and
                    hits >= 0.8 * ev.compared and hits >= 2 * second)
        result[prop] = (concept, accepted, second)
    return result


def report(totals, train, test, predictions, gold):
    correct = accepted = top = 0
    print("field", "subjects", "candidate", "accepted", "train", "runner_hits",
          "test", "key", sep="\t")
    for prop in sorted(set(totals) | set(gold)):
        concept, take, runner = predictions.get(prop, (None, False, 0))
        a, b = train.get((prop, concept), Evidence()), test.get((prop, concept), Evidence())
        top += concept in gold.get(prop, set())
        if take:
            accepted += 1
            correct += concept in gold.get(prop, set())
        print(prop, totals.get(prop, 0), concept or '-', '+' if take else '-',
              f'{a.matched}/{a.compared}', runner, f'{b.matched}/{b.compared}',
              '|'.join(sorted(gold.get(prop, ()))), sep='\t')
    print(f"subjects_by_field={sum(totals.values())} top={top} correct={correct} "
          f"accepted={accepted} gold={sum(map(len, gold.values()))}", file=sys.stderr)


def proposals(predictions, card, witness):
    for prop, (concept, take, _) in predictions.items():
        if take:
            record = dict(type="means", card=card, field=prop, concept=concept,
                          witness=witness, stage="discover")
            digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
            event = typed.event("discover/" + digest, card, record,
                                by="teacher/discover.py", ver="1")
            error = typed.check(json.loads(event))
            if error:
                raise ValueError(error)
            yield event


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("store", "fields", "key", "card", "reference"):
        parser.add_argument(arg)
    parser.add_argument("--proposals", help="new JSONL file for review, never poured")
    parser.add_argument("--witness", help="target witness, defaults to card")
    parser.add_argument("--contexts", help="JSONL pairs from teacher/contexts.py")
    parser.add_argument("--challenges", help="new TSV of counterexamples")
    parser.add_argument("--identity", action="store_true")
    args = parser.parse_args()
    if bool(args.contexts) != bool(args.challenges):
        parser.error("use --contexts and --challenges together")
    witness = args.witness or args.card
    if args.reference in (args.card, witness):
        parser.error("choose a separate reference witness")
    uri = Path(disk.world(args.store)).resolve().as_uri() + "?mode=ro"
    db = sqlite3.connect(uri, uri=True)
    try:
        db.execute("begin")
        kinds = dict(db.execute("select name, kind from concept where many=0"))
        identity = None
        if args.identity:
            from identity import Identity
            identity = Identity.load(db)
        refs = references(db, args.reference, {c for c in kinds if args.identity and kinds[c] == "name"})
    finally:
        db.close()
    if not refs:
        parser.error("no reference claims")
    challenges = None
    if args.contexts:
        with open(args.contexts, encoding="utf8") as stream:
            challenges = Challenges(dict(json.loads(line) for line in stream))
    totals, train, test = measure(records(args.fields), args.card, refs, kinds, challenges, identity)
    if identity is not None:
        print(dict(identity.stats), file=sys.stderr)
    if not totals:
        parser.error("no fields for this card")
    predictions = predict(totals, train)
    if challenges is not None:
        with open(args.challenges, "x", encoding="utf8") as out:
            predictions = challenges.review(predictions, out)
    if args.key == "-":
        if not args.proposals:
            parser.error("supply --proposals when running without a key")
    else:
        evaluate(args, totals, train, test, predictions)
    if args.proposals:
        events = list(proposals(predictions, args.card, witness))
        with open(args.proposals, "x", encoding="utf8") as out:
            out.writelines(events)


def evaluate(args, totals, train, test, predictions):
    gold = defaultdict(set)
    for row in records(args.key):
        if row["type"] == "means" and row.get("card") == args.card:
            if row["witness"] == args.reference:
                parser.error("the reference witness is in the key")
            gold[row["field"]].add(row["concept"])
    if not gold:
        parser.error("no key for this card")
    report(totals, train, test, predictions, gold)


if __name__ == "__main__":
    main()
