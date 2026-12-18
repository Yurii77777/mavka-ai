"""Audit short attributed questions without printing excerpts, labels or URLs."""
from collections import Counter
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

import overlap
import question_exam as first
from question_exam import require
import selection_exam as trial
from selection_data import digest, load
import taxonomy

ROOT = Path(__file__).resolve().parents[1]
PROPERTIES = dict(K="kind", U="purpose", M="material", P="part")


def words(text):
    clean = unicodedata.normalize("NFC", text).casefold().replace("’", "'").replace("ʼ", "'")
    return tuple(re.findall(r"\w+(?:'\w+)*", clean))


class Document(HTMLParser):
    """Only the published preview, excluding site navigation and related pages."""
    def __init__(self):
        super().__init__()
        self.depth = self.documents = 0
        self.author = None
        self.parts = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "a" and a.get("class") == "tb-lib-author-link":
            self.author = digest(a["href"])
        if tag == "div":
            if self.depth:
                self.depth += 1
            elif a.get("class") == "doc-content":
                self.depth = 1
                self.documents += 1
        if self.depth and tag in ("p", "br", "li", "tr", "td"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if self.depth and tag == "div":
            self.depth -= 1

    def handle_data(self, text):
        if self.depth:
            self.parts.append(text)


def verify_source(record, html):
    page = Document()
    page.feed(html)
    page.close()
    require(page.documents == 1 and not page.depth and page.author == record["author"]
            and record["date"] in html, "source attribution mismatch")
    text = "".join(page.parts)
    start, width = record["start"], record["length"]
    require(start >= 0 and digest(text) == record["body"] and text[start:start+width] == record["q"],
            "source excerpt mismatch")


def validate(row, subjects):
    text = row["q"]
    require(digest(text) == row["sha256"] and len(text) == row["length"] <= 145
            and 2 <= len(words(text)) <= 14
            and re.fullmatch(r"""[а-яіїєґА-ЯІЇЄҐ’ʼ', \-—–\u00a0«»„“”"]+\?""", text),
            "invalid question")
    source = re.fullmatch(r"https://naurok\.com\.ua/[a-z0-9-]+-(\d+)\.html", row["url"])
    require(source and source[1] == row["site_id"] and row["start"] >= 0
            and re.fullmatch(r"\d{1,2} [а-яі]+ (?:201[789]|202[01])", row["date"])
            and all(re.fullmatch("[0-9a-f]{64}", row[k]) for k in ("body", "author")),
            "invalid document coordinates")
    label = row["first"]
    require(row["second"] == label, "reviewers disagree")
    if label in (["D"], ["A"]):
        return
    require(len(label) == 5 and label[0] in PROPERTIES and label[1] in subjects,
            "unknown subject or property")
    _, _, action, value, sign = label
    require((action == "get" and not value and sign == 0) or
            (action == "check" and sign in {-1, 1} and value and value in " ".join(text.split())),
            "invalid proposed value")


def public_material(directory, panel):
    """No sealed corpus or dialogue logs. Include retired prompts and all open controls."""
    files = ("train", "cal", "open", "guard")
    first.verify("SHA256", first.DATA, [first.DATA / "trial.json", *(first.DATA / (f + ".jsonl") for f in files)])
    forums = load(trial.verified_path(directory, "discussions"))
    earlier = [trial.read(directory, key) for key in ("independent", "probe")]
    texts = [r["text"] for data in [*(first.rows(k) for k in files), *forums.values(), *earlier] for r in data]
    texts.extend(text for _, text in overlap.material(ROOT / "teacher/lessons"))
    for name in ("ability-audit", "intro-original/intro-audit", "intro-original/intro-dev"):
        lines = (ROOT / "results" / (name + ".tsv")).read_text(encoding="utf-8").splitlines()
        texts.extend(line.split("\t", 1)[1] for line in lines)
    # Also retire wording already visible in examples and regression fixtures.
    quoted = re.compile(r"""[«"“']([а-яіїєґА-ЯІЇЄҐ’ʼ', \-—–\u00a0]{3,144}\?)[»"”']""")
    for path in [ROOT / "README.md", *(ROOT / "docs").glob("*.md"), *(ROOT / "teacher").glob("*_test.py")]:
        texts.extend(quoted.findall(path.read_text(encoding="utf-8")))
    require(sha256(panel.read_bytes()).hexdigest() == taxonomy.SNAPSHOT, "wrong wording panel")
    with ZipFile(panel) as source:
        rows = json.loads(source.read("evidence-20261216/objects-20261216/panel.json"))
        texts.extend(text for _, _, text in rows)
    return forums, texts


def choose(rows, exposed):
    """Select before scoring. One author and one document per question, rare properties first."""
    known = {words(q) for q in exposed}
    clean = [r for r in rows if words(r["q"]) not in known]
    groups = Counter(r["first"][0] for r in clean)
    used, authors, documents, sample = set(), set(), set(), []
    ordered = sorted(clean, key=lambda r: (r["sha256"], r["site_id"]))

    def take(labels, limit, named=None):
        for row in ordered:
            if len(sample) >= limit:
                return
            if row["first"][0] not in labels or (named is not None and named != row["named"]):
                continue
            key = words(row["q"])
            if key in used or row["site_id"] in documents or row["author"] in authors:
                continue
            used.add(key)
            authors.add(row["author"])
            documents.add(row["site_id"])
            sample.append(row)

    for group in sorted(PROPERTIES, key=lambda k: (groups[k], k)):
        take({group}, len(sample) + 1)
    take(PROPERTIES, 60)
    take({"A"}, len(sample) + 10)
    take({"D"}, min(80, len(sample) + 20), named=False)
    take({"D"}, 100, named=True)
    take({"D"}, 100)
    sample.sort(key=lambda r: r["sha256"])
    excluded = sum(r["first"][0] in PROPERTIES for r in rows) - sum(groups[k] for k in PROPERTIES)
    info = dict(agreed=len(rows), repeated=len(rows) - len(clean), exposed_targets=excluded,
                prior=digest("\n".join(sorted(set(exposed)))),
                selected=len(sample), authors=len(authors), documents=len(documents),
                mix=dict(Counter(r["first"][0] for r in sample)),
                sources=dict(Counter(r.get("part", "") for r in sample)),
                requests=dict(Counter(r["first"][2] for r in sample if r["first"][0] in PROPERTIES)),
                named_controls=sum(r["first"][0] in {"D", "A"} and r["named"] for r in sample),
                fingerprint=digest("\n".join(r["sha256"] for r in sample)))
    return sample, info
