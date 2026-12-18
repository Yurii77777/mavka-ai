"""Fill gaps offline from pinned Ukrainian reference entries. No query or exam input."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import sys
from typing import NamedTuple
from urllib.parse import quote
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dictionary as base
from dictionary import clean, definition, playroom, typed, utter
import meronyms
import proof
from reference import Reference

SNAPSHOT = "a31ff30b9fad7d83f3833a4254da96d76dd30438e3d375ede480d2afa9e9319c"
COURSE = base.LESSONS / "object-handbook.jsonl"
ENCYCLOPEDIA, LEXICON, NEWSUM = "uk.wikipedia.org", "uk.wiktionary.org", "slovnyk.me"
SITES = {ENCYCLOPEDIA: "Вікіпедія", LEXICON: "Вікісловник", NEWSUM: "СУМ-20"}
STRESSED = str.maketrans("áéíóý", "аеіоу")


def records(path):
    data = path.read_bytes()
    if sha256(data).hexdigest() != SNAPSHOT:
        raise ValueError("unexpected reference archive")
    with ZipFile(BytesIO(data)) as archive:
        for filename in sorted(archive.namelist()):
            if filename == "sum20.json":
                for word, row in json.loads(archive.read(filename)).items():
                    if row:
                        yield NEWSUM, dict(row, word=word)
                continue
            site = filename.rsplit("-", 1)[0]
            if site not in SITES:
                continue
            for row in json.loads(archive.read(filename))["query"]["pages"]:
                if "missing" not in row:
                    yield site, row


def gloss(row):
    """Only the first numbered sense of one Ukrainian noun. Never examples."""
    content = row["revisions"][0]["slots"]["main"]["content"]
    _, marker, article = content.partition("{{=uk=}}")
    article = article.partition("{{=")[0]
    if not marker or article.count("{{імен uk") != 1 or "{{Омон" in article:
        return ""
    sections = re.split(r"(?m)^[=;]+\s*Значення\s*=*\s*$", article)
    if len(sections) != 2:
        return ""
    first = re.match(r"#(?![#:*])([^\n]+)", sections[1].lstrip())
    if not first:
        return ""
    text = re.split(r"\{\{(?:семантика|приклад)|<ref", first[1])[0]
    text = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]|]+)\]\]", r"\1", text)
    if re.search(r"[{}\[\]<>]", text):
        return ""
    text = re.split(r"‖|//|;", text)[0]
    return re.sub(r"\s+і т\. (?:ін|д)\.", "", text).strip()


def plain(text):
    while base.GROUP.search(text):
        text = base.GROUP.sub(" ", text)
    return " ".join(clean(text).split()).strip(". ")


def article_url(site, word, rev):
    if site == NEWSUM:
        return f"https://{site}/dict/newsum/" + quote(word.replace(" ", "_"))
    return f"https://{site}/w/index.php?oldid={rev}"


def newsum(word, row):
    """Use the numbered definition only, never illustrations or cross-references."""
    if row["title"] != [word] or row["url"] != article_url(NEWSUM, word, ""):
        return (), "title"
    header = clean(base.unescape(base.TAG.sub("", row["heading"])))
    if (row["entries"] != 1 or header.partition(",")[0] != word
            or not re.search(r"\b(?:ч|ж|с|мн)\.(?:, збірн\.)?$", header)):
        return (), "no-clear-noun"
    first = row["first"]
    if 'color:brown' not in first or 'color:blue' in first:
        return (), "no-definition"
    text = base.unescape(base.TAG.sub("", first))
    text = re.sub(r"^1\. ", "", text)
    text = re.sub(r"\s+і т\. (?:ін|д)\.", "", text)
    text = re.sub(r"^Вигот\. ", "Виготовлений ", text)
    text = re.sub(r"^Зробл\. ", "Зроблений ", text)
    if not text or not text[0].isupper() or "//" in text:
        return (), "indirect-or-qualified"
    return tuple(plain(x) for x in text.split("; ")[:2]), ""


def entry(word, sid, row):
    """Match a site link, page identity and the actual subject of the lead."""
    if clean(row["title"]) != word:
        return (), "title"
    if "revisions" in row:
        text = plain(gloss(row))
        return ((text,), "") if text else ((), "no-clear-noun")
    props = row["pageprops"]
    if "disambiguation" in props or props.get("wikibase_item") != sid:
        return (), "identity"
    subject, dash, body = plain(row["extract"].partition("\n")[0]).partition(" — ")
    if not dash or subject.split(",", 1)[0].strip().translate(STRESSED) != word:
        return (), "headword"
    return tuple(re.split(r"[.;]\s+", body.removeprefix("це "))[:2]), ""


def readings(words, pages):
    by_id, by_word, by_heading = {}, {}, {}
    for site, row in pages:
        if site == NEWSUM:
            by_heading[row["word"]] = row
        elif site == LEXICON:
            by_word[clean(row["title"])] = row
        elif site == ENCYCLOPEDIA and row.get("pageprops", {}).get("wikibase_item"):
            by_id[row["pageprops"]["wikibase_item"]] = row
    for word, sid in words.items():
        for site, row in ((ENCYCLOPEDIA, by_id.get(sid)), (LEXICON, by_word.get(clean(word))),
                          (NEWSUM, by_heading.get(word))):
            if not row or not sid:
                yield word, sid, site, "", "", 0, "", "no-entry"
                continue
            digest = sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
            if site == NEWSUM:
                rev = row["sha256"]
                sentences, reason = newsum(word, row)
            else:
                rev = row["lastrevid"] if "extract" in row else row["revisions"][0]["revid"]
                sentences, reason = entry(clean(word), sid, row)
            for pos, text in enumerate(sentences or ("",), 1):
                yield word, sid, site, str(rev), digest, pos, text, reason


def material(reader, word, article, materials):
    """Manufacture must be explicit in SUM and the material already typed elsewhere."""
    blocks = [base.unescape(base.TAG.sub("", b)) for b in article.split(r"\n") if 'margin-left:1em' in b]
    if not blocks or clean(blocks[0].partition(",")[0]) != word:
        return
    sources = [match[1] for part in blocks if (match := re.fullmatch(
        r"// (?:Зробл\.|Вигот\.|Зробл\., вигот\.) (?:із|зі|з) ([\w’']+)\.", part.strip()))]
    if len(sources) == 1:
        noun = definition.phrase(reader, [clean(sources[0])], 0, "gent")
        if noun and noun.lemma in materials:
            return noun.lemma


class Backlink(NamedTuple):
    noun: str
    homonym: int
    sense: int
    via: str


def licensed(reader, proposal, index, materials):
    rel, value, method, link = proposal
    if not link:
        return value, "", ""
    if method == "joint":
        rows = [index.get(key, ()) for key in link]
        if not all(len(group) == 1 for group in rows):
            return None, "", ""
        return (value, ", ".join(str(g[0][0]) for g in rows), ", ".join(g[0][1] for g in rows))
    matches = index.get(link.noun if isinstance(link, Backlink) else link, ())
    if len(matches) != 1:
        return None, "", ""
    line, digest, article = matches[0]
    sense = base.heading(link, article, whole=True)[0]
    if method == "usual-adjective":
        value = material(reader, link, article, materials)
    elif method == "usual-use":
        if not re.match(r"^Виріб\b", sense):
            value = None
    elif method == "usual-filling":
        if value not in definition.fillings(reader, utter.words(clean(sense))):
            value = None
    elif method in {"partitive", "usual-partitive"}:
        if value not in materials or not re.match(r"^Частина\b", sense):
            value = None
    elif method == "attribute":
        if not re.search(r"(^|; )(?:частина|деталь) ", sense, re.I):
            value = None
    elif method == "usual-source":
        if value not in materials and "для виготовлення " not in sense:
            value = None
    return value, line, digest


def reciprocal(reader, word, text, index, kinds=None):
    """Keep a reading only if exactly one lemma and sense points back to the whole.

    Membership in a class does not imply that all its parts are present.
    A mention plus an independently grounded class gives at most context.
    """
    anchors = {**(kinds or {}), clean(word): ""}
    for forms in dict.fromkeys(definition.noun_forms(reader, text)):
        if any(len(index.get(k, ())) != 1 for k in forms):
            continue
        matches = set()
        for noun in forms:
            groups = base.noun_senses(noun, index[noun][0][2])
            for i, group in enumerate(groups, 1):
                for n, gloss in group.items():
                    sense = plain(re.split(r"//|;|◊|∆", gloss)[0])
                    for owner in definition.owners(reader, sense):
                        if owner in anchors:
                            matches.add(Backlink(noun, i, n, anchors[owner]))
        if len(matches) == 1:
            link, = matches
            yield "part", link.noun, "usual-reciprocal" if link.via else "reciprocal", link


def proposals(reader, word, pos, text, verbs, index, kinds=None):
    if not definition.affirmative(text):
        return
    yield from definition.supplement(reader, text, verbs, continuation=pos > 1)
    if pos == 1:
        yield from reciprocal(reader, word, text, index, kinds)
        rows = index.get(clean(word), ())
        if len(rows) == 1:
            source = plain(base.heading(clean(word), rows[0][2])[0])
            matches = set(definition.modifiers(reader, source))
            for adj in definition.modifiers(reader, text):
                if adj in matches:
                    yield "material", adj, "usual-adjective", adj
        for noun in definition.fillings(reader, utter.words(text)):
            yield "material", noun, "usual-filling", clean(word)


def project(reader, book, documents, index, parts=()):
    """Freeze coverage before adding anything. An accepted answer cannot teach itself."""
    documents = tuple(documents)
    known = set(book.inferred)
    ids, materials, types = defaultdict(set), set(), defaultdict(dict)
    for key, facts in book.cells.items():
        for fact in facts:
            ids[clean(fact.label)].add(fact.target)
            if fact.basis != "assertion":
                known.add(key)
            if fact.concept == "material":
                materials.add(clean(fact.label))
            if key[1] == "kind" and proof.documented(fact):
                types[key[0]].setdefault(clean(fact.label), fact.id)
    verbs = base.actions(index)
    facts, audit, accepted = {}, [], {}
    for word, sid, site, rev, digest, pos, text, reason in documents:
        row = (word, site, rev, digest, pos)
        kinds = {label: via for label, via in types[sid].items() if len(ids[label]) == 1}
        candidates = dict.fromkeys(proposals(reader, word, pos, text, verbs, index, kinds))
        if not candidates:
            audit.append((*row, "", "", "", "", "", reason or "no-frame"))
        for proposal in candidates:
            rel, label, method, link = proposal
            value, number, checksum = licensed(reader, proposal, index, materials)
            targets = ids.get(clean(value), ()) if value else ()
            if (sid, rel) in known:
                decision = "already-covered"
            elif not value:
                decision = "unconfirmed"
            elif len(targets) > 1:
                decision = "ambiguous-target"
            elif sid in targets or clean(value) == clean(word):
                decision = "self-reference"
            else:
                target = next(iter(targets), "handbook/" + rel + "/" + value)
                key = sid, rel, target
                basis = "context" if method.startswith("usual-") else "definition"
                repeated = key in facts and typed.BASES.index(facts[key][2]) >= typed.BASES.index(basis)
                decision = "repeat" if repeated else basis
                at = f"{word} · {pos} · {method}"
                if number:
                    at += f" · СУМ-11 {number}"
                if isinstance(link, Backlink):
                    at += f" · {link.noun} {link.homonym}.{link.sense}"
                    if link.via:
                        at += f" · {link.via}"
                if method == "usual-adjective":
                    at += f", {index[clean(word)][0][0]}"
                origin = dict(source=SITES[site], rev=rev, doc=article_url(site, word, rev), at=at)
                if not repeated:
                    if key in accepted:
                        i = accepted[key]
                        audit[i] = (*audit[i][:-1], "weaker")
                    accepted[key] = len(audit)
                    facts[key] = value, origin, basis
            audit.append((*row, rel, method, value or label, number, checksum, decision))
    # Prefer the explicit object of an action to a second copy of its bare
    # head. Keep different objects, the same head on other subjects and
    # independently known target identities.
    details = {(sid, value.partition(" ")[0]) for (sid, rel, _), (value, _, basis) in facts.items()
               if rel == "purpose" and basis == "definition" and " " in value}
    for key, i in accepted.items():
        sid, rel, target = key
        if rel == "purpose" and target.startswith("handbook/") and (sid, facts[key][0]) in details:
            del facts[key]
            audit[i] = (*audit[i][:-1], "more-specific")
    names = {sid: word for word, sid, *_ in documents}
    for key, label, origin, line, digest in parts:
        sid, rel, target = key
        decision = "already-covered"
        if (sid, rel) not in known and key not in facts:
            decision = "context"
            facts[key] = label, origin, decision
        audit.append((names[sid], "WordNet", origin["rev"], meronyms.DIGEST, origin["at"],
                      rel, "meronym", label, line, digest, decision))
    return facts, audit


def events(facts, existing):
    for basis in sorted({row[2] for row in facts.values()}):
        witness = "handbook/" + basis
        yield dict(id=witness, op="assert", origin=dict(
            source="Mavka", rev=SNAPSHOT, doc="dictionary-20261218.zip"),
            record=dict(type="witness", witness=witness, of="handbook", basis=basis))
    nodes = set(existing)
    for (subject, rel, target), (value, origin, basis) in facts.items():
        if target not in nodes:
            nodes.add(target)
            yield dict(id="node/" + target, op="assert", origin=origin,
                       record=dict(type="thing", thing=target, title=value))
        key = sha256(value.encode()).hexdigest()[:16]
        yield dict(id=f"handbook/{subject}/{rel}/{key}", op="assert", origin=origin,
                   record=dict(type="claim", stage="objects", witness="handbook/" + basis, thing=subject,
                               concept=rel, way="definition", value={"thing": target}, key=value))


def compile_course(archive, dictionary, source, wordnet):
    words, _, _ = base.catalogue()
    docs = list(readings(words, records(archive)))
    uk = playroom.Ukrainian()
    prior = [p for p in playroom.REFERENCE if p != COURSE]
    book = Reference(prior, uk.terms, "objects:uk")
    wanted = {k for *_, text, _ in docs for token in utter.words(text)
              for k, p, *_ in uk.reader.word(token, False) if p in {"NOUN", "ADJF"}}
    wanted.update(map(clean, words))
    index = base.articles(dictionary, wanted)
    parts = meronyms.evidence(uk.reader, docs, index, *meronyms.read(source, archive, wordnet))
    facts, audit = project(uk.reader, book, docs, index, parts)
    with base.pour.classroom(prior, {"thing", "names", "concept", "witness", "claim", "lesson", "field"}) as school:
        batch = list(events(facts, (sid for sid, in school.c.execute("select sid from thing"))))
    for row in batch:
        if error := typed.check(row):
            raise ValueError(f"{row['id']}: {error}")
    course = "".join(json.dumps(e, ensure_ascii=False, separators=(",", ":")) + "\n" for e in batch)
    log = StringIO()
    writer = csv.writer(log, delimiter="\t", lineterminator="\n")
    writer.writerow(("word", "site", "rev", "page_sha256", "sentence", "relation",
                     "construction", "value", "sum_line", "sum_sha256", "decision"))
    writer.writerows(audit)
    print(len(words), "names", len(facts), "claims", dict(Counter(rel for _, rel, _ in facts)))
    return {COURSE: course, base.RESULTS / "handbook.tsv": log.getvalue()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("dictionary", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("wordnet", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for path, text in compile_course(args.archive, args.dictionary, args.source, args.wordnet).items():
        if args.write:
            path.write_text(text, encoding="utf-8")
        elif text.encode() != path.read_bytes():
            raise SystemExit("mismatched handbook output: " + path.name)
        print(sha256(text.encode()).hexdigest(), path.name)
