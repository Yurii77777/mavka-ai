"""Replay the fixed wording panel against the active course, independently of any exam."""
import argparse
from collections import Counter
from contextlib import closing
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dictionary
from playroom import Course
from taxonomy import SNAPSHOT

COLUMNS = {"kind": "Категорія", "purpose": "Призначення", "part": "Частини", "material": "Матеріал"}


def public(row):
    unique = {}
    for link in row.claims:
        unique[link.label] = max(unique.get(link.label, 0), link.strength)
    return " · ".join(("можливо, " if score == 1 else "") + label
                      for label, score in sorted(unique.items(), key=lambda p: -p[1]))


def channels(cases, store, tokenizer):
    """Replay each known wording through both public entry points in a fresh conversation."""
    import hear
    import playroom

    for name, start in (("game", playroom.hub), ("chat", lambda: hear.hub(store, tokenizer, memory=":memory:"))):
        counts = Counter()
        with closing(start()) as hub:
            for i, (question, reading) in enumerate(cases):
                response = hub.hear(i, question) or {}
                ids = tuple(f.id for f in reading.evidence)
                if (response.get("from") != "reference" or response["by"] != ids
                        or (response["subject"], response["concept"]) != (reading.subject, reading.concept)
                        or response["status"] != reading.status or response["values"] != reading.values
                        or any(value not in response["text"] for value in reading.values)):
                    raise ValueError(f"{name} differs from the reference at panel row {i+1}")
                counts["responses"] += 1
                if ids:
                    why = hub.hear(i, "Чому?") or {}
                    if (why.get("by") != ids or why["status"] != "proof"
                            or any(value not in why["text"] for f in reading.evidence
                                   for field, value in f.origin if field in ("doc", "at"))):
                        raise ValueError(f"{name} lost evidence at panel row {i+1}")
                    counts["explanations"] += 1
                    counts["with_supplement"] += any(k.startswith("handbook/") for k in ids)
        print(name, dict(counts))


def grid(archive, check_channels=None):
    if sha256(archive.read_bytes()).hexdigest() != SNAPSHOT:
        raise ValueError("expected the pinned panel archive")
    with ZipFile(archive) as source:
        panel = json.loads(source.read("evidence-20261216/objects-20261216/panel.json"))
    words, _, _ = dictionary.catalogue()
    book = Course(talk=None).reference
    rows = {word: {} for word in words}
    counts = Counter()
    cases = []
    for word, old, question in panel:
        rel = "purpose" if old == "use" else old
        if rel not in COLUMNS:
            continue
        result = book.read(question)
        if (not result or (result.subject, result.concept) != (words[word], rel)
                or rel in rows[word]):
            raise ValueError("unexpected reading in the wording panel: " + question)
        rows[word][rel] = result
        counts[result.status] += 1
        cases.append((question, result))
    if check_channels:
        channels(cases, *check_channels)
    output = StringIO()
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    writer.writerow(("Назва", *COLUMNS.values(), "Через родину", "Без підтвердження", "Ідентифікатор"))
    covered = 0
    for word, entries in rows.items():
        values = [public(entries[k]) for k in COLUMNS]
        if any(values):
            covered += 1
        pending = []
        for k, name in COLUMNS.items():
            other = {f.target for f in entries[k].alternatives}
            if other:
                pending.append(f"{name} ({len(other)})")
        via = " → ".join(c.label for c in entries["kind"].premises)
        writer.writerow((word, *values, via, ", ".join(pending), words[word]))
    print(covered, "of", len(words), "names", dict(counts))
    return output.getvalue()


def recovery(legacy, previous, current):
    """A downstream comparison only. Neither historical table enters the compiler."""
    def cells(data):
        return {(row["Назва"], label): row[label] for row in csv.DictReader(StringIO(data), delimiter="\t")
                for label in COLUMNS.values()}

    def values(cell):
        return {dictionary.clean(v.removeprefix("можливо, ")): not v.startswith("можливо, ")
                for v in cell.split(" · ") if v}

    old, prior, now = map(cells, (legacy, previous, current))
    if not old.keys() == prior.keys() == now.keys():
        raise ValueError("different coverage panels")
    report = StringIO()
    out = csv.writer(report, delimiter="\t", lineterminator="\n")
    out.writerow(("Назва", "Властивість", "Раніше", "Тепер", "Колишніх значень", "Збіг", "З них непевних"))
    totals = Counter()
    for k, former in old.items():
        if prior[k]:
            totals["unchanged" if prior[k] == now[k] else "changed"] += 1
        elif former:
            before, after = values(former), values(now[k])
            common = before.keys() & after.keys()
            weak = sum(not after[v] for v in common)
            out.writerow((*k, former, now[k], len(before), len(common), weak))
            totals.update(lost=1, filled=bool(after), identical=former == now[k], shared=bool(common),
                          same_set=before.keys() == after.keys(), former=len(before), common=len(common), weak=weak)
        elif now[k]:
            totals["new"] += 1
    print(dict(totals))
    return report.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--channels", nargs=2, metavar=("STORE", "TOKENIZER"))
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("LEGACY", "PREVIOUS"))
    args = parser.parse_args()
    table = grid(args.archive, args.channels)
    path = dictionary.RESULTS / "objects-current.tsv"
    if args.write:
        path.write_text(table, encoding="utf-8")
    elif table.encode() != path.read_bytes():
        raise SystemExit("current coverage differs from recorded output")
    if args.compare:
        data = recovery(*(p.read_text(encoding="utf-8") for p in args.compare), table)
        report = dictionary.RESULTS / "handbook-recovery.tsv"
        if args.write:
            report.write_text(data, encoding="utf-8")
        elif data.encode() != report.read_bytes():
            raise SystemExit("current recovery differs from recorded output")
