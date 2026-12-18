"""Build definition evidence from the pinned SUM-11 tabfile, never during a chat."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import file_digest, sha256
from html import unescape
from io import StringIO
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "kb"), str(ROOT / "teacher"), str(ROOT)]
import playroom
import pour
import typed
from lang.uk import definition, utter

ZIP = "df5887bc7aefd4e02baa077d8c4796b2ea3ede27202940a9564451306170f23d"
URL = ("https://github.com/bakustarver/ukr-dictionaries-list-opensource/releases/download/"
       "ukr-ukr_SUM-11_or_1/Tabfile-ukr-ukr_SUM-11_or_1.zip")
SOURCE = dict(source="СУМ-11", doc=URL, rev=ZIP)
RESULTS = ROOT / "results"
LESSONS = ROOT / "teacher" / "lessons"
NOUN = re.compile(r",\s*(?:ч|ж|с|сер|мн|чол|жін)[.,]")
GROUP = re.compile(r"\([^()]*\)")
TAG = re.compile(r"<[^>]*>")
DIMINUTIVE = re.compile(r"Зменш\.(?:-пестл\.)? до ([\w’']+)(?: 1)?\.?")


def clean(text):
    return text.replace("\u0301", "").replace("’", "'").replace("ʼ", "'").casefold()


def noun_senses(word, article):
    """Numbered definitions by noun homonym. Ignore examples and other parts of speech."""
    senses, active = [], False
    for block in article.split(r"\n"):
        if 'margin-left:1em' not in block:
            continue
        line = unescape(TAG.sub("", block)).replace("\u0301", "").strip()
        if 'color="maroon"' in block:
            entry = line.partition(",")[0].rstrip("¹²³⁴⁵")
            match = NOUN.search(line)
            active = clean(entry) == word and match is not None
            if active:
                senses.append({1: line[match.end():].strip()})
        elif active and (numbered := re.match(r"^(\d+)\. (.*)$", line)):
            senses[-1][int(numbered[1])] = numbered[2]
    return senses


def heading(word, article, *, whole=False):
    """One noun homonym, its first literal definition, never example quotations."""
    senses = noun_senses(word, article)
    if len(senses) != 1:
        return "", "homonyms" if senses else "no-noun"
    return re.split(r"//|◊|∆" if whole else r"//|;|◊|∆", senses[0][1])[0].strip(), ""


def sense(word, article):
    core, reason = heading(word, article)
    if reason:
        return "", reason
    core = re.sub(r"\s+і т\. (?:ін|д)\.", "", GROUP.sub(" ", core))
    core = re.sub(r"^збірн\.\s+", "", " ".join(core.split()).strip(" ."))
    if not core or not core[0].isupper() or "." in core or not core.isprintable():
        return "", "indirect-or-qualified"
    return core, ""


def actions(index):
    """Use the dictionary's own explicit derivation marker, never a word ending."""
    result = {}
    for word, rows in index.items():
        if len(rows) != 1:
            continue
        n, checksum, body = rows[0]
        text, _ = heading(word, body)
        if re.match(r"^Дія\b[^.]* за знач\.?\s+\w", text):
            result[word] = n, checksum
    return result


def designation(word, article):
    """An adjective's explicit designation still needs a matching use of the whole object."""
    blocks = [unescape(TAG.sub("", b)).replace("\u0301", "")
              for b in article.split(r"\n") if 'margin-left:1em' in b]
    if (blocks and clean(blocks[0].partition(",")[0]) == word
            and all(line.startswith("//") for line in blocks[1:])):
        targets = [s for s in " ".join(blocks).split("//") if re.match(r"\s*Признач\. для ", s)]
        if len(targets) == 1:
            return targets[0].partition(".")[2].strip()
    return ""


def entries(rows, wanted):
    index = defaultdict(list)
    for number, row in enumerate(rows, 1):
        term, sep, body = row.partition(b"\t")
        if sep and (word := clean(term.decode("utf-8-sig"))) in wanted:
            index[word].append((number, sha256(row).hexdigest(), body.decode()))
    return index


def articles(path, wanted):
    with path.open("rb") as f:
        if (digest := file_digest(f, "sha256").hexdigest()) != ZIP:
            raise ValueError("unexpected dictionary digest " + digest)
    with ZipFile(path) as archive:
        name, = [name for name in archive.namelist() if name.endswith(".txt")]
        with archive.open(name) as f:
            return entries(f, wanted)


def catalogue():
    """Resolve the original named concepts before adding any dictionary claims."""
    with (RESULTS / "objects.tsv").open(encoding="utf8") as f:
        words = [r["Назва"] for r in csv.DictReader(f, delimiter="\t")]
    derived = {"object-senses.jsonl", "object-handbook.jsonl", "object-language.jsonl"}
    paths = [p for p in playroom.REFERENCE if p.name not in derived]
    with pour.classroom(paths, {"thing", "names", "concept", "witness", "claim", "lesson", "field"}) as school:
        aliases = dict(school.c.execute("select name,thing from alias group by name having count(distinct thing)=1"))
        ranks, bases = set(), {}
        for w, row in school.c.execute("select name,body from witness"):
            source = json.loads(row)
            ranks.update(source.get("partitions", {}))
            bases[w] = source.get("basis", "assertion")
        kinds, targets = set(), defaultdict(set)
        for sid, rel, obj, label, witness in school.c.execute(
                "select thing,concept,obj,key,witness from claim where sign=1"):
            if rel in ranks or rel == "kind" and bases.get(witness) != "assertion":
                kinds.add(sid)
            targets[sid, rel, clean(label)].add(obj)
    return {word: aliases.get(word) for word in words}, kinds, targets


def project(reader, words, kinds, targets, index):
    audit, facts = [], {}
    # Identity and evidence are different. A unique existing label can
    # name a target. It does not prove any relation to another subject.
    identities = defaultdict(set)
    for (_, _, label), ids in targets.items():
        identities[label].update(ids)
    verbs = actions(index)
    for word, sid in words.items():
        term = clean(word)
        rows = index.get(term, ())
        indirect = False
        if not rows and (pair := definition.compound(reader, term)):
            term, rows, indirect = pair[1], index.get(pair[1], ()), True
        if not sid or len(rows) != 1:
            audit.append((word, "", "", "", "", "", "", "unresolved-alias" if not sid else "no-unique-entry"))
            continue
        (number, checksum, body), = rows
        text, reason = (designation(term, body), "no-designation") if indirect else sense(term, body)
        candidates = list(definition.extract(reader, text, verbs)) if text else []
        if not candidates:
            audit.append((word, number, checksum, "", "", "", "", reason or "no-frame"))
        for rel, label, method, link in candidates:
            if indirect:
                method = "modifier"
            step, digest = verbs[link] if link else ("", "")
            known = targets.get((sid, rel, clean(label)), ())
            ids = known or identities[clean(label)]
            if rel == "kind" and sid in kinds:
                reason = "existing-category"
            elif indirect and (rel != "purpose" or len(targets.get((sid, "use", clean(label)), ())) != 1):
                reason = "uncorroborated"
            elif len(ids) > 1:
                reason = "ambiguous-target"
            elif method in ("source", "attribute") and not known:
                reason = "uncorroborated"
            else:
                obj = next(iter(ids), f"sum11/{rel}/{label}")
                where = f"{term} · {number} · {method}"
                if link:
                    where += f" → {link} · {step}"
                origin = dict(SOURCE, at=where)
                reason = "accepted"
                facts.setdefault((sid, rel, obj), (label, origin))
            audit.append((word, number, checksum, rel, method, step, digest, reason))
    return facts, audit


def events(facts):
    yield dict(id="sum11/definitions", op="assert", origin=SOURCE,
               record=dict(type="witness", witness="SUM11", of="SUM11", basis="definition"))
    yield dict(id="sum11/purpose", op="assert", origin=SOURCE,
               record=dict(type="concept", concept="purpose", kind="name", many=True))
    nodes = set()
    for (subject, rel, target), (value, origin) in facts.items():
        if target.startswith("sum11/") and target not in nodes:
            nodes.add(target)
            yield dict(id="node/" + target, op="assert", origin=origin,
                       record=dict(type="thing", thing=target, title=value))
        key = sha256(value.encode()).hexdigest()[:16]
        yield dict(id=f"sum11/{subject}/{rel}/{key}", op="assert", origin=origin,
                   record=dict(type="claim", stage="objects", witness="SUM11", thing=subject,
                               concept=rel, way="definition", value={"thing": target}, key=value))


def ground(derived):
    """Do not silently teach the original 'use' relation as intended purpose."""
    originals = {r["id"]: r["record"] for _, r in typed.read(LESSONS / "objects.jsonl")}
    for _, row in typed.read(LESSONS / "objects-uk.jsonl"):
        old = originals[row["origin"]["doc"]]
        if old["concept"] != "use":
            continue
        matches = [e for e in derived if e["record"].get("concept") == "purpose"
                   and e["record"].get("thing") == old["thing"]]
        source = dict(source="Mavka", rev="3", doc=row["id"])
        replacement = dict(id="purpose/" + row["id"], target=row["id"], origin=source)
        if len(matches) == 1:
            source["doc"] = matches[0]["id"]
            yield dict(replacement, op="replace", record=dict(row["record"], key=matches[0]["record"]["key"]))
        else:
            yield dict(replacement, op="withdraw")


def compile_course(archive):
    words, kinds, targets = catalogue()
    reader = playroom.Reader()
    requested = {clean(w) for w in words}
    requested.update(pair[1] for w in words if (pair := definition.compound(reader, w)))
    index = articles(archive, requested)
    related = set()
    for word, rows in index.items():
        for _, _, body in rows:
            text = sense(word, body)[0] if word in words else designation(word, body)
            for token in utter.words(text.casefold()):
                related.update(k for k, pos, _, _ in reader.word(token, False) if pos == "NOUN")
    index.update(articles(archive, related - index.keys()))
    facts, audit = project(reader, words, kinds, targets, index)
    batch = list(events(facts))
    batch.extend(ground(batch))
    for row in batch:
        if error := typed.check(row):
            raise ValueError(f"{row['id']}: {error}")
    course = "".join(json.dumps(e, ensure_ascii=False, separators=(",", ":")) + "\n" for e in batch)
    log = StringIO()
    writer = csv.writer(log, delimiter="\t", lineterminator="\n")
    writer.writerow(("term", "line", "row_sha256", "relation", "construction", "linked_line",
                     "linked_sha256", "decision"))
    writer.writerows(audit)
    print(len(words), "names", len(facts), "claims", dict(Counter(rel for _, rel, _ in facts)))
    return {LESSONS / "object-senses.jsonl": course, RESULTS / "definitions.tsv": log.getvalue()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--write", action="store_true", help="regenerate the course and rejection ledger")
    args = parser.parse_args()
    for path, text in compile_course(args.archive).items():
        if args.write:
            path.write_text(text, encoding="utf-8")
        elif text.encode() != path.read_bytes():
            raise SystemExit("mismatched dictionary output: " + path.name)
        print(sha256(text.encode()).hexdigest(), path.name)
