"""Rebuild disjoint rank identifiers from an archived taxonomy, without a live API."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from urllib.parse import parse_qs, urlsplit
import xml.etree.ElementTree as ET
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dictionary

SNAPSHOT = "dcd3aaf6f4d76341cb5af7e86b4a43b7c6ec6b8c21e9075306c01d677ff32797"
OUTPUT = Path(__file__).resolve().parent / "lessons" / "object-taxa.jsonl"


def identifier(entity):
    """Require one unqualified current NCBI ID, respecting preferred rank."""
    active = [c for c in entity["claims"]["P685"] if c["rank"] != "deprecated"]
    claims = [c for c in active if c["rank"] == "preferred"] or active
    if any(c.get("qualifiers") for c in claims):
        raise ValueError("qualified taxon identity")
    result, = {c["mainsnak"]["datavalue"]["value"] for c in claims}
    return result


def partitions(claims, records, entities):
    """Read each rank from the lineage. Distinct graph IDs must denote distinct taxa."""
    tables = defaultdict(dict)
    assignments = {}
    versions = set()
    for item in claims:
        r, source = item["record"], item["origin"]
        versions.add((source["source"], source["rev"]))
        child, = parse_qs(urlsplit(source["doc"]).query)["id"]
        relation, target = r["concept"], r["value"]["thing"]
        parent, = [p for p in records[child].findall("LineageEx/Taxon")
                   if p.findtext("Rank") == relation]
        code = parent.findtext("TaxId")
        if not code or code != identifier(entities[target]):
            raise ValueError("lineage and target identity disagree")
        if assignments.setdefault((r["thing"], relation), code) != code:
            raise ValueError("competing assignments to one rank")
        tables[relation][target] = code
    if any(len(set(ids.values())) != len(ids) for ids in tables.values()):
        raise ValueError("two targets denote the same taxon")
    version, = versions
    return version, dict(tables)


def aliases(rows, groups, lexicon):
    """Only shorten common names of groups with verified taxon identities.

    A short head must recur in distinct compound variants or be explicitly
    equated to a known name. Diminutives may then refer to those names.
    """
    reader = dictionary.playroom.Reader()
    full, shortened, pending = defaultdict(set), defaultdict(dict), {}
    for row in rows:
        r = row["record"]
        if r["type"] != "names":
            continue
        sid = r["thing"]
        for word in r["names"]:
            if sid.startswith("term/") and len(r["names"]) == 1:
                pending[word] = row["id"]
                continue
            full[word].add(sid)
            if pair := dictionary.definition.compound(reader, word):
                shortened[pair[0]].setdefault(sid, {})[word] = row["origin"]
    roots, extra = {}, {}
    for head, matches in shortened.items():
        if len(matches) != 1 or head in full:
            continue
        sid, = matches
        if sid not in groups:
            continue
        roots[head] = sid
        forms = matches[sid]
        if len(forms) > 1:
            extra[head] = sid, dict(next(iter(forms.values())), at=" · ".join(sorted(forms)), by="head")
    index = dictionary.articles(lexicon, set(roots) | set(pending))
    def link(word, pattern):
        if len(index.get(word, ())) == 1:
            n, _, body = index[word][0]
            text, _ = dictionary.heading(word, body)
            if match := re.fullmatch(pattern, text):
                ref = dictionary.clean(match[1])
                return ref, dict(dictionary.SOURCE, at=f"{word} · {n} → {ref}")
        return "", None
    for head, sid in roots.items():
        match, origin = link(head, r"Те саме, що ([\w’']+)\.?")
        if full.get(match) == {sid}:
            extra[head] = sid, origin
    resolved = extra.copy()
    for word in pending.keys() - resolved.keys():
        base, origin = link(word, r"Зменш\.(?:-пестл\.)? до ([\w’']+)(?: 1)?\.?")
        if base in resolved and word not in full and word not in shortened:
            extra[word] = resolved[base][0], origin
    for word, (sid, origin) in sorted(extra.items()):
        op = dict(op="replace", target=pending[word]) if word in pending else dict(op="assert")
        yield dict(id=f"name/{sid}/{word}", origin=origin, **op,
                   record=dict(type="names", thing=sid, names={word: 1}))


def course(path, lexicon):
    if sha256(path.read_bytes()).hexdigest() != SNAPSHOT:
        raise ValueError("expected the pinned evidence archive")
    with ZipFile(path) as archive:
        def raw(name):
            return archive.read("evidence-20261216/v2/" + name)
        entries = list(map(json.loads, raw("object-taxa.jsonl").splitlines()))
        base = list(map(json.loads, archive.read("evidence-20261216/objects-20261216/objects.jsonl").splitlines()))
        groups = {sid for sid, data in json.loads(raw("compared.json")).items()
                  if isinstance(data["identity"], list)}
        entities = json.loads(raw("taxa.json"))
        entities.update(json.loads(raw("domestic.json"))["entities"])
        records = {}
        for name in ("lineages.xml", "families.xml", "pets.xml"):
            for node in ET.fromstring(raw(name)).findall("Taxon"):
                key = node.findtext("TaxId")
                if key in records:
                    raise ValueError("duplicate taxonomy record")
                records[key] = node

    witness, = [i for i in entries if i["record"]["type"] == "witness"]
    claims = [i for i in entries if i["record"].get("witness") == witness["record"]["witness"]
              and i["record"]["type"] == "claim"]
    (source, rev), ids = partitions(claims, records, entities)
    if witness["origin"]["source"] != source:
        raise ValueError("mismatched witness")
    witness["origin"]["rev"] = rev
    witness["record"]["partitions"] = ids
    # Drop every historic dictionary annotation, including alias decisions.
    targets = {r["record"]["value"]["thing"] for r in claims}
    subjects = {r["record"]["thing"] for r in claims}
    for row in entries:
        record = row["record"]
        if row["origin"]["source"] == dictionary.SOURCE["source"]:
            continue
        if record["type"] == "thing" and record["thing"] not in targets | subjects:
            continue
        if record["type"] == "claim" and row not in claims:
            continue
        if record["type"] == "concept" and record["concept"] in ids:
            record["many"] = False
        if record["type"] == "names":
            base.append(row)
        yield row
    yield from aliases(base, groups & subjects, lexicon)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("lexicon", type=Path)
    parser.add_argument("--write", action="store_true", help="regenerate the lesson file")
    args = parser.parse_args()
    result = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                     for r in course(args.archive, args.lexicon))
    if args.write:
        OUTPUT.write_text(result, encoding="utf-8")
    elif OUTPUT.read_bytes() != result.encode("utf-8"):
        raise SystemExit("taxonomy differs from this archive")
    print(sha256(result.encode()).hexdigest(), OUTPUT.name)
