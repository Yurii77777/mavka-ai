# wiki.py - what the tools of the teacher that read the Ukrainian Wikipedia agree on: how its things and events are named.
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kb"))
SOURCE = "ukwiki"
def sid(wid): return f"{SOURCE}:{int(wid)}"          # the name of a thing for ever: the number of its page
def label(title):                                    # how the thing is said in an answer: the title without what stands in brackets
    return re.sub(r"\s*\(.*?\)", "", title).strip() or title
def things(files):                                   # the things the teacher named already (the events "thing" of these files), in their order -> (thing, title)
    import json
    for path in files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if '"type": "thing"' in line[:400]: r = json.loads(line)["record"]; yield r["thing"], r["title"]
HERE = os.path.dirname(os.path.abspath(__file__)); BOOK = os.path.join(HERE, "textbook.tsv")
def desk(store):                                     # the desk of the teacher: its own tables (cards, rules, patterns); the store of the model is only read
    import sqlite3
    p = os.path.join(os.path.dirname(os.path.abspath(store)), "teacher"); os.makedirs(p, exist_ok=True)
    c = sqlite3.connect("file:" + os.path.join(p, SOURCE + ".sqlite"), uri=True); c.execute("attach database ? as m", ("file:" + os.path.abspath(store) + "/kb.sqlite?mode=ro",)); return c
def year(val):                                       # the year of a typed date
    m = re.search(r"(?<!\d)(\d{4})(?!\d)", val) or re.search(r"(?<!\d)(\d{3})(?!\d)", val); return m.group(1) if m else None
def fields(book=BOOK, brackets=False):               # which concept a typed template of the first sentence speaks for (the textbook says it); with brackets: the places (1), (2) too
    of = {}
    for l in open(book, encoding="utf-8"):
        if l.strip() and not l.startswith("#"):
            p = l.rstrip("\n").split("\t"); of.update({f.strip().lower(): p[0] for f in p[-1].split("|") if f.startswith("{{") or (brackets and f[:1] == "(" and f[-1:] == ")")})
    return of
def number(key):                                     # a number as the teacher wrote its key ("287 135", "1,41 млрд", "143.67") -> in digits with a point, or None
    from decimal import Decimal
    m = re.fullmatch(r"(\d+(?:[  ]\d{3})*|\d+)(?:[.,](\d+))?(?: (тис|млн|млрд))?", key.strip())
    if not m: return None
    x = Decimal(re.sub(r"\D", "", m.group(1)) + ("." + m.group(2) if m.group(2) else "")) * {None: 1, "тис": 10 ** 3, "млн": 10 ** 6, "млрд": 10 ** 9}[m.group(3)]
    s = format(x, "f"); return s.rstrip("0").rstrip(".") if "." in s else s
def templates(c, book=BOOK):                         # what the typed templates of the first sentences give -> {(article, concept): the template's value}
    of = fields(book); return {(a, of[field]): val for a, field, val in c.execute("select art, field, val from lead") if field.startswith("{{") and of.get(field)}
