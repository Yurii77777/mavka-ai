"""Verify part and substance pointers against WordNet 3.1 and Ukrainian entries."""
from collections import defaultdict
from hashlib import sha256
import json
import tarfile
from zipfile import ZipFile

import dictionary
import taxonomy

URL = "https://wordnetcode.princeton.edu/wn3.1.dict.tar.gz"
DIGEST = "3f7d8be8ef6ecc7167d39b10d66954ec734280b5bdcd57f7d9eafe429d11c22a"
POINTERS = {"%p": "part", "%s": "material"}


def synsets(item):
    claims = [c for c in item["claims"].get("P8814", ()) if c["rank"] != "deprecated"]
    claims = [c for c in claims if c["rank"] == "preferred"] or claims
    return {c["mainsnak"]["datavalue"]["value"] for c in claims
            if not c.get("qualifiers") and c["mainsnak"]["snaktype"] == "value"}


def parts(nouns, sense):
    """Offsets and pointer counts, never a search in an English gloss."""
    start = int(sense[:-2])
    row = nouns[start:nouns.index(b"\n", start)].split(b" | ", 1)[0].decode().split()
    if row[0] + "-" + row[2] != sense:
        raise ValueError("WordNet synset offset mismatch")
    first = 4 + int(row[3], 16) * 2
    for i in range(first + 1, first + 1 + 4 * int(row[first]), 4):
        symbol, offset, pos, scope = row[i:i+4]
        if symbol in POINTERS and pos == "n" and scope == "0000":
            yield POINTERS[symbol], offset + "-n"


def evidence(reader, docs, index, items, targets, nouns):
    """One source sense and a one-to-one link between part sense and target.

    A label must also occur in the corresponding lead. A mention is weak
    corroboration, never sufficient to confirm a proposed fact.
    """
    reverse = defaultdict(set)
    senses = {key: synsets(item) for key, item in targets.items()}
    for key, links in senses.items():
        for sense in links:
            reverse[sense].add(key)
    mentions = defaultdict(dict)
    for word, sid, site, rev, _, n, text, _ in docs:
        if site != "uk.wikipedia.org" or not text or sid not in items:
            continue
        for forms in dictionary.definition.noun_forms(reader, text):
            if len(forms) != 1:
                continue
            lemma, = forms
            mentions[sid][lemma] = rev, n, "", ""
            if len(index.get(lemma, ())) == 1:
                line, digest, article = index[lemma][0]
                match = dictionary.DIMINUTIVE.fullmatch(dictionary.heading(lemma, article)[0])
                if match:
                    mentions[sid][dictionary.clean(match[1])] = rev, n, line, digest
    for sid, words in mentions.items():
        source = synsets(items[sid])
        if len(source) != 1 or not next(iter(source)).endswith("-n"):
            continue
        sense, = source
        for rel, other in parts(nouns, sense):
            if len(reverse[other]) != 1:
                continue
            target, = reverse[other]
            label = targets[target]["labels"].get("uk", {}).get("value")
            if not label or target == sid or senses[target] != {other}:
                continue
            tokens = dictionary.utter.words(dictionary.clean(label))
            head = dictionary.definition.phrase(reader, tokens, 0, "nomn")
            if not head or head.end != len(tokens) or head.lemma not in words:
                continue
            rev, n, line, digest = words[head.lemma]
            path = f"{sid}@{items[sid]['lastrevid']} → {target}@{targets[target]['lastrevid']}"
            ref = f"uk.wikipedia.org/?oldid={rev} · {n}" + (f" · СУМ-11 {line}" if line else "")
            origin = dict(source="Princeton WordNet", doc=URL, rev="3.1",
                          at=f"data.noun · {sense} → {other} · Wikidata {path} · {ref}")
            yield (sid, rel, target), label, origin, line, digest


def read(source, archive, wordnet):
    if sha256(source.read_bytes()).hexdigest() != taxonomy.SNAPSHOT:
        raise ValueError("unexpected item archive")
    if sha256(wordnet.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("unexpected WordNet release")
    with ZipFile(source) as raw:
        items = json.loads(raw.read("evidence-20261216/objects-20261216/items.json"))
    with ZipFile(archive) as raw:
        targets = json.loads(raw.read("wn-items.json"))["entities"]
        found = json.loads(raw.read("wn-uk.json"))["results"]["bindings"]
        if set(targets) != {r["item"]["value"].split("/")[-1] for r in found}:
            raise ValueError("incomplete WordNet target set")
    with tarfile.open(wordnet, "r:gz") as raw:
        entry, = (item for item in raw if item.name.endswith("/data.noun") and item.isfile())
        return items, targets, raw.extractfile(entry).read()
