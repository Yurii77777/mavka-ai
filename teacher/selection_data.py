"""Recover anonymous, verbatim forum excerpts for the offline trial.

The committed index contains no messages or session URLs. Source metadata
is used solely to verify the split and never leaves this module as features.
"""
import argparse
import csv
import gzip
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, urlsplit

DATA = Path(__file__).resolve().parent / "trials" / "selection"
SPLITS = ("train", "cal", "guard")


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def site(host):
    return re.sub(r"^(?:(?:www|m)\.)+", "", host.lower().rstrip("."))


def discussion(url):
    """Use the discussion, ignoring page, session, post and tracking fields."""
    link = urlsplit(unescape(unescape(url)))
    values = parse_qs(link.query, keep_blank_values=True).get("t", [])
    path = re.search(r"/topic,(\d+)(?:\.|/|$)", link.path)
    if path:
        values.append(path[1])
    if not link.hostname or len(values) != 1 or not re.fullmatch("[0-9]+", values[0]):
        raise ValueError("missing or ambiguous discussion id")
    host = site(link.hostname)
    return host, digest(f"{host}/{int(values[0])}")


def index():
    with (DATA / "discussions.tsv").open(encoding="utf-8", newline="") as source:
        records = list(csv.DictReader(source, delimiter="\t"))
    validate(records)
    return records


def validate(records):
    for field in ("record", "topic", "sha256"):
        if len({r[field] for r in records}) != len(records):
            raise ValueError("repeated " + field)
    sites = {k: {site(r["site"]) for r in records if r["split"] == k} for k in SPLITS}
    if set(r["split"] for r in records) != set(SPLITS):
        raise ValueError("unexpected discussion split")
    if sites["guard"] & (sites["train"] | sites["cal"]):
        raise ValueError("control site used in training or calibration")


def excerpt(record, post):
    start, size = int(record["start"]), int(record["length"])
    body = post["text"]
    text = body[start:start + size]
    if (str(post["id"]) != record["record"] or post["sensitive"] != "no"
            or discussion(post["url"]) != (record["site"], record["topic"])
            or digest(body) != record["body"] or start < 0 or size <= 0
            or len(text) != size or digest(text) != record["sha256"]):
        raise ValueError("mismatched forum document " + record["record"])
    return text


def recover(records, posts):
    pending = {r["record"]: r for r in records}
    fragments = {}
    for post in posts:
        key = str(post["id"])
        if key in pending:
            fragments[key] = excerpt(pending.pop(key), post)
            if not pending:
                break
    if pending:
        raise ValueError(f"missing {len(pending)} forum documents")
    return [fragments[r["record"]] for r in records]


def load(path):
    """Reject partial, edited, reordered or unregistered inputs."""
    result = {name: [] for name in SPLITS}
    with path.open(encoding="utf-8") as stream:
        for r, line in zip(index(), stream, strict=True):
            text = json.loads(line)
            if digest(text) != r["sha256"] or len(text) != int(r["length"]):
                raise ValueError("wrong forum excerpt " + r["record"])
            result[r["split"]].append(dict(text=text, family="discussion-" + r["topic"],
                                           key=["pass", "", "", "", 0], expected="?", proof=[]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="MaCoCu-uk 1.0, JSONL or JSONL.gz")
    parser.add_argument("output", type=Path, help="new, private JSONL file outside the repository")
    args = parser.parse_args()
    source = gzip.open if args.archive.suffix == ".gz" else open
    with source(args.archive, "rb") as stream:
        texts = recover(index(), map(json.loads, stream))
    with args.output.open("x", encoding="utf-8") as out:
        args.output.chmod(0o600)
        for text in texts:
            print(json.dumps(text, ensure_ascii=False), file=out)
    print({name: len(items) for name, items in load(args.output).items()})


if __name__ == "__main__":
    main()
