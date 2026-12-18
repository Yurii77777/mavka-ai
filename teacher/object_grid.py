"""Replay the fixed wording panel against the active course, independently of any exam."""
import argparse
from collections import Counter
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


def grid(archive):
    if sha256(archive.read_bytes()).hexdigest() != SNAPSHOT:
        raise ValueError("expected the pinned panel archive")
    with ZipFile(archive) as source:
        panel = json.loads(source.read("evidence-20261216/objects-20261216/panel.json"))
    words, _, _ = dictionary.catalogue()
    book = Course(talk=None).reference
    rows = {word: {} for word in words}
    counts = Counter()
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    table = grid(args.archive)
    path = dictionary.RESULTS / "objects-current.tsv"
    if args.write:
        path.write_text(table, encoding="utf-8")
    elif table.encode() != path.read_bytes():
        raise SystemExit("current coverage differs from recorded output")
