# typed.py - the one template of knowledge. Everything the model knows comes to it written so, and in no other way.
#
# The teacher reads a source (an encyclopedia, a book, a table) and writes what it says as events, one a line (JSONL).
# The model does not read sources: it takes events (kb/pour.py). The template is the same for every source.
#
# An event:
#   {"id": "...", "op": "assert", "origin": {...}, "record": {...}}            this is so
#   {"id": "...", "op": "replace", "target": "ID", "origin": {...}, "record": {...}}   the event ID said it wrong: this instead
#   {"id": "...", "op": "withdraw", "target": "ID", "origin": {...}}           the event ID is taken back
#   id      the name of the event, its own for ever. The same event poured twice changes nothing; another event under
#           a name that is taken is refused.
#   origin  where it comes from: "source" (who speaks: "an encyclopedia", "a book"), and when they are known "doc" (the page),
#           "rev" (its version), "at" (the place in it), "by" (the tool that read it), "ver" (the version of the tool).
#           A field may name the publishers it depends on in "derived_from". An explicit [] means unknown.
#           Omission keeps the declaration of the witness. Upstream names never grant additional votes.
#
# A record is one of:
#   thing    {"type": "thing", "thing": "book:42", "title": "Чорна рада (фільм)", "label": "Чорна рада"}
#            a thing the model can speak of. "thing" is its name for ever; the title tells it from its namesakes,
#            the label is how it is said in an answer.
#   text     {"type": "text", "thing": T, "passages": [["A sentence.", "One more."], ["The next passage."]],
#             "sorts": [["Nw", "Nw"], ["Nww"]]}
#            what is written about the thing, cut by the teacher into passages and sentences. One text for a thing.
#            sorts: for every sentence one letter a word (a word is a run of letters and digits), what the word may
#            be as an answer. The model does not look at a word to tell a year from a name: the teacher says it.
#              y a year   n another number   N a name   P a name that stands as a place   F a patronymic
#              w a common word   - nothing that could be an answer
#   names    {"type": "names", "thing": T, "names": {"кобзар": 12, "тарас шевченко": 340}}
#            by which words people mean the thing, and how many times; small letters.
#   links    {"type": "links", "thing": T, "to": {"book:7": 3}}
#            which things its text points at, and how many times.
#   concept  {"type": "concept", "concept": "дата народження", "kind": "year"}
#            a named bond a thing may have. kind: year | num | name | word. "many": true - it holds several values at once.
#            "changes": true - it holds one value at a time, and a later one takes the place of an earlier one ("місце");
#            not together with "many". Read by the facts of a talk (kb/own.py, docs/own.md). The store of the world (kb/world.py) writes it down with
#            the concept; the loader (kb/pour.py) refuses such a concept: its store holds no order of sayings.
#   witness  {"type": "witness", "witness": "card", "of": "card", ...}
#            "partitions": {concept: {target: source_id}} declares disjoint values
#            at a single rank of a versioned source. Missing entries grant no exclusion.
#            who says the claims, and what it is made of ("of": the origin: two witnesses of one origin read one text).
#            Optional "basis" records how the assertion is supported. It does not supply a probability or another vote.
#            How it is believed is one of:
#              "p": 0.9            declared (1 = certain)
#              "reference": true   the witness the others are measured against; itself measured by the exact ways
#              "measure": "ways"   every way of saying is measured apart against the reference; "exact": [ways read exactly]
#              "measure": "lines"  every claim carries its own "p"
#              "measure": "marks"  it says marks only, and a mark is not judged
#              (nothing)           measured as a whole against the reference
#   claim    {"type": "claim", "thing": T, "concept": C, "value": {"thing": T2}, "key": "1856",
#             "said": "27 серпня 1856", "sign": 1, "witness": W, "way": "card", "p": 0.97, "stage": "school",
#             "evidence": [{"thing": T, "passage": 0}]}
#            a witness says the bond holds (sign 1) or does not (sign -1). value is one of:
#              {"thing": T2}                  the thing the bond leads to
#              {"date": "1856-08-27"}         a date, as exact as it is known: "1856", "1856-08", "1856-08-27"; "-0044" is 44 BC
#              {"number": "1055.5"}           a number, in digits with a point
#              {"range": ["1914", "1918"]}    from a number to a number
#              {"text": "романтизм"}          a word or a name, in the one writing that tells it from the other values
#            A concept of the kind "year" takes a date or a text, "num" a number, a range or a text, the others a
#            thing or a text. The model keeps the year of a date and the number without spare zeros: two witnesses
#            that write one value in two ways say the same. A unit is not a part of the value: it is said in the key.
#            key: the answer as it is said. said: as the source wrote it. stage: the lesson it belongs to; a stage
#            can be left out and let back as a whole. evidence: the passages of texts where it is written (the
#            passage 0 is the first of the text of the thing); a text that a claim stands on is not taken back or
#            replaced before the claim.
#            valid: {"from": "1991-12-05", "to": "1994-07-19"} - the period the bond holds for, when the source says it; dates as
#            exact as they are known; "to": "open" - it still lasts; a bound left out is not known. The day of "to" is the
#            first day it holds no more. Kept by the store of kb/world.py alone: the graph holds no time, the loader writes nothing of it into the books.
#            The concept "це" is a mark: a word by which the thing is told from its namesakes.
#   field    {"type": "field", "thing": T, "card": "Письменник", "field": "місце народження",
#             "raw": "[[Моринці]], [[Київська губернія]]", "values": [{"said": "Моринці", "thing": T2}, {"said": "Київська губернія"}]}
#            what a source says of a thing in a cell of its own: a card and a field of it, by the names the source gives
#            them. raw: the value as the source wrote it. values: the same value laid out in items; an item is its words
#            ("said") and every reading it admits: "thing" (the thing it names), "date", "number", "range" (written as
#            in a claim). Nothing is chosen and nothing is thrown away here: a field no concept is known for is kept.
#            Kept by the store of kb/world.py alone. The bonds are drawn from it by a fixed algorithm (kb/bonds.py).
#            An item can retain "qualifiers": ["..."] for unresolved conditions. Such a field stays in
#            the archive, but cannot produce an unconditional claim until the conditions are resolved.
#   means    {"type": "means", "field": "місце народження", "concept": "місце народження", "witness": "card", "stage": "school"}
#            the field of this name says this concept, by this witness; "card": "Письменник" - in the cards of this name only.
#            A field may mean several concepts (a date and a place in one cell): the kind of a concept takes the item it
#            can hold. A wrong line here is mended by one event: the fields are in the store, nothing is read again.
#   lesson   {"type": "lesson", "question": "Хто зняв «Титанік»?", "key": "Кемерон", "stage": "exp:lessons"}
#            a question and what the teacher takes for the right answer (a key of kb/mark.py); or "verdict": "good" | "bad"
#            on the answer the model gives now.
#
# usage: python3 kb/typed.py FILE [FILE ...]    is every line an event of the template? how many of each kind
import sys, os, re, json, hashlib
from decimal import Decimal
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mark
from common import WORD, L
SCHEMA = 1; OPS = ("assert", "replace", "withdraw"); KINDS = ("year", "num", "name", "word"); IS = L.MARK       # the name of the mark concept: the language pack says it (lang/)
TYPES = ("thing", "text", "names", "links", "concept", "witness", "claim", "lesson", "form", "referent", "dialog", "construction", "composition", "field", "means"); MEASURES = ("ways", "lines", "marks")
BASES = ("assertion", "context", "citation", "definition")
ORIGIN = ("source", "doc", "rev", "at", "by", "ver", "derived_from")
ITEM = ("said", "thing", "date", "number", "range")          # what an item of a field may carry
MOST = 2 ** 63 - 1                                   # the largest whole number a store holds (SQLite): a count and the number of a passage end here
LEAST = 1e-9                                         # the least reliability a claim may carry (p): what is right once in a milliard weighs -20.7 nats, and nothing is measured finer. kb/belief.py takes every p from here up to 1
OWN = ("teacher", "experience")                      # the witnesses the model has by itself (kb/graph.py): known to every store, declared by no event
SORTS = "-wNPFyn"                                    # the sorts of a word; in the store a word of the sort SORTS[i] is the byte i + 1
USES = ("argument", "possessor", "reference", "ask"); TARGETS = ("entity", "place", "time", "number")     # what a form of the language does in a question, and what it stands for or asks for
GENDERS = ("m", "f", "n"); NUMBERS = ("sg", "pl"); REFKINDS = ("person", "place", "work", "body")          # how a thing is pointed at; what a thing is
READINGS = ("chain", "flat", "unsupported"); SLOT = "*"; DEEP = 3    # how a nested question is read; the place of a construction for a name or another construction; the most bonds in a chain
SLOTS = ("subject", "answer", "concept")             # what a turn of a dialog leaves for the turns after it
VALUES = ("thing", "date", "number", "range", "text"); DATE = re.compile(r"-?\d{4}(-(0[1-9]|1[0-2])(-(0[1-9]|[12]\d|3[01]))?)?"); NUMBER = re.compile(r"-?\d+(\.\d+)?")
def date(x):                                         # is it a date of the template, and a day the calendar has? ("2001-02-31" is none; before the year 1 the calendar is not ours, and February may have 29 days)
    if not (isinstance(x, str) and DATE.fullmatch(x)): return False
    p = x.lstrip("-").split("-"); y = int(p[0]); leap = x[0] == "-" or (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0))
    return len(p) < 3 or int(p[2]) <= (31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)[int(p[1]) - 1]
def num(x): return isinstance(x, (int, float)) and not isinstance(x, bool)      # a number of JSON; true and false are not numbers
def value(v):                                        # is it a value of the template?
    if not isinstance(v, dict) or len(v) != 1 or next(iter(v)) not in VALUES: return False
    k, x = next(iter(v.items()))
    if k == "date": return date(x)
    if k == "number": return isinstance(x, str) and bool(NUMBER.fullmatch(x))
    if k == "range": return isinstance(x, list) and len(x) == 2 and all(isinstance(y, str) and NUMBER.fullmatch(y) for y in x) and Decimal(x[0]) <= Decimal(x[1])      # compared as written, to the last digit
    return text(x)
OPEN = "open"; FAR = 10 ** 9                         # the end of a period that still lasts; further than any date
def span(d):                                         # a date as exact as it is known -> the days it may be: [the first, the day after the last), as whole numbers that keep the order ("-0044" is 44 BC)
    neg = d[0] == "-"; p = d.lstrip("-").split("-"); y = -int(p[0]) if neg else int(p[0]); m = int(p[1]) if len(p) > 1 else None; day = int(p[2]) if len(p) > 2 else None
    lo = y * 10000 + (m or 1) * 100 + (day or 1)
    return (lo, lo + 1) if day else (lo, y * 10000 + (m + 1) * 100 + 1) if m else (lo, (y + 1) * 10000 + 101)
def eve(x):                                          # a day as span() writes it -> the day before it, by the calendar: the day before the first of March is the last of February
    y, md = divmod(x, 10000); m, d = divmod(md, 100)
    if d > 1: return x - 1
    y, m = (y, m - 1) if m > 1 else (y - 1, 12); return y * 10000 + m * 100 + (31, 29 if y < 0 or (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)[m - 1]
def period(v):                                       # is it a period of validity of the template?
    if not isinstance(v, dict) or not v or any(k not in ("from", "to") for k in v): return False
    if "from" in v and not date(v["from"]): return False
    if "to" in v and not (v["to"] == OPEN or date(v["to"])): return False
    return not ("from" in v and v.get("to", OPEN) != OPEN and span(v["to"])[1] <= span(v["from"])[0])
def covers(valid, date):                             # does a claim hold at a date? "yes" | "part" (it may: a bound is not known, or not as exactly as the date asks) | "no" | "unknown" (no period was said)
    if not valid: return "unknown"
    q = span(date); f = span(valid["from"]) if "from" in valid else None; t = None if valid.get("to") in (None, OPEN) else span(valid["to"]); still = valid.get("to") == OPEN
    may = (f[0] if f else -FAR, eve(t[1]) if t else FAR)   # the days it may hold: from the first day the beginning may be to the last day the end may be
    sure = (eve(f[1]) if f else FAR, t[0] if t else (FAR if still else -FAR))      # the days it holds for sure: from the last day the beginning may be to the first day the end may be; an end not said is not known
    if q[1] <= may[0] or q[0] >= may[1]: return "no"
    return "yes" if sure[0] <= q[0] and q[1] <= sure[1] else "part"
def plain(x):                                        # a number without spare zeros: "1055.50" and "1055.5" are one value
    neg = x.startswith("-"); a, _, b = x.lstrip("-").partition("."); a = a.lstrip("0") or "0"; b = b.rstrip("0"); x = a + ("." + b if b else "")
    return ("-" if neg and x != "0" else "") + x
def held(v, kind):                                   # how the store keeps a value of a concept of this kind; None - the concept does not take such a value
    k, x = next(iter(v.items()))
    if k == "thing": return None if kind in ("year", "num") else x
    if k == "date": return plain(x[:5] if x[0] == "-" else x[:4]) if kind == "year" else None
    if k == "number": return plain(x) if kind == "num" else None
    if k == "range": return plain(x[0]) + ".." + plain(x[1]) if kind == "num" else None
    return re.sub(r"\s+", " ", x).strip().lower()
def text(x, most=400): return isinstance(x, str) and bool(x.strip()) and len(x) <= most and "\n" not in x and "\t" not in x
def counts(x): return isinstance(x, dict) and bool(x) and all(text(k) and isinstance(v, int) and not isinstance(v, bool) and 0 < v <= MOST for k, v in x.items())
def agree(a):                                        # {"gender": ["f"], "number": ["sg"]}: the readings that may be; a missing one is not known
    return isinstance(a, dict) and all(k in ("gender", "number") for k in a) and all(isinstance(v, list) and v and all(x in (GENDERS if k == "gender" else NUMBERS) for x in v) and len(set(v)) == len(v) for k, v in a.items())      # what it holds is looked at before it is counted: a list in the place of a word is refused, not raised on
def origin(o, i):                                    # where a slot of the turn i is from: the question itself, a slot of an earlier turn, or not known
    return o is None or o == "current" or (isinstance(o, list) and len(o) == 2 and isinstance(o[0], int) and not isinstance(o[0], bool) and 0 <= o[0] < i and o[1] in SLOTS)
def only(r, must, may=()):                           # the record has the keys it must have and no key it may not
    lost = [k for k in must if k not in r]; odd = [k for k in r if k not in must and k not in may and k != "type"]
    return f"the key «{lost[0]}» is missing" if lost else f"the key «{odd[0]}» is not of this record" if odd else None
def labels(values):
    return (isinstance(values, list) and all(text(v, 120) for v in values)
            and len(set(values)) == len(values))
def record(r):                                       # -> what is wrong with a record, or None
    if not isinstance(r, dict) or r.get("type") not in TYPES: return f"the type of a record is one of: {', '.join(TYPES)}"
    t = r["type"]
    if t == "thing":
        return only(r, ("thing", "title"), ("label",)) or (None if text(r["thing"], 200) and text(r["title"]) and text(r.get("label", r["title"])) else "thing, title and label are short lines of text")
    if t == "text":
        bad = only(r, ("thing", "passages", "sorts"))
        if bad: return bad
        p = r["passages"]; so = r["sorts"]
        if not isinstance(p, list) or not p or not all(isinstance(x, list) and x and all(isinstance(s, str) and s.strip() and "\n" not in s for s in x) for x in p): return "passages are lists of sentences, none of them empty"
        if not isinstance(so, list) or len(so) != len(p) or not all(isinstance(y, list) and len(y) == len(x) and all(isinstance(m, str) for m in y) for x, y in zip(p, so)): return "sorts have the shape of the passages: a line of letters for every sentence"
        for x, y in zip(p, so):
            for s, m in zip(x, y):
                if len(m) != len(WORD.findall(s)) or m.strip(SORTS): return f"the sorts «{m}» do not fit the sentence «{s[:80]}»: one letter of «{SORTS}» for every word"
        return None if text(r["thing"], 200) else "the thing has no name"
    if t == "field":
        bad = only(r, ("thing", "card", "field", "raw", "values"))
        if bad: return bad
        if not (text(r["thing"], 200) and text(r["card"], 80) and text(r["field"], 80) and isinstance(r["raw"], str) and r["raw"].strip() and len(r["raw"]) <= 4000 and isinstance(r["values"], list)): return "a field has a thing, the names of its card and of itself, the value as the source wrote it (4000 letters at the most) and a list of items"
        for x in r["values"]:
            # Unresolved qualifications belong to the reading they constrain.
            if isinstance(x, dict) and "qualifiers" in x:
                if not labels(x["qualifiers"]) or not x["qualifiers"]: return "qualifiers are nonempty, distinct labels"
                x = {k:v for k,v in x.items() if k != "qualifiers"}
            if not isinstance(x, dict) or not text(x.get("said")) or any(k not in ITEM for k in x) or not all(value({k: v}) for k, v in x.items() if k != "said"): return "an item of a field is its words (said) and the readings it admits: thing, date, number, range"
        return None
    if t == "means": return only(r, ("field", "concept", "witness", "stage"), ("card",)) or (None if text(r["field"], 80) and text(r["concept"], 80) and r["concept"] != IS and text(r["witness"], 80) and text(r["stage"], 80) and text(r.get("card", "-"), 80) else "means: the name of a field, a concept, a witness, a stage; a card when it holds for one card only")
    if t == "names": return only(r, ("thing", "names")) or (None if text(r["thing"], 200) and counts(r["names"]) and all(k == k.lower() for k in r["names"]) else "names: {a name in small letters: how many times}")
    if t == "links": return only(r, ("thing", "to")) or (None if text(r["thing"], 200) and counts(r["to"]) else "to: {a thing: how many times}")
    if t == "concept":
        bad = only(r, ("concept", "kind"), ("many", "changes")) or (None if text(r["concept"], 80) and r["concept"] != IS and r["kind"] in KINDS and isinstance(r.get("many", False), bool) and isinstance(r.get("changes", False), bool) else f"a concept has a name and a kind, one of: {', '.join(KINDS)}")
        return bad or ("a concept that holds several values at once does not change by succession: many or changes, not both" if r.get("many") and r.get("changes") else None)
    if t == "witness":
        bad = only(r, ("witness", "of"), ("p", "reference", "measure", "exact", "how", "basis", "partitions"))
        if bad: return bad
        if "basis" in r and r["basis"] not in BASES: return "unknown basis for a witness"
        if "partitions" in r:
            partitions = r["partitions"]
            if not isinstance(partitions, dict) or not partitions:
                return "partitions must declare at least one rank"
            for rank, ids in partitions.items():
                if (not text(rank, 80) or not isinstance(ids, dict) or not ids
                        or not all(text(k, 200) and text(v, 200) for k, v in ids.items())
                        or len(set(ids.values())) != len(ids)):
                    return "one distinct source identity per target in a partition"
        if not text(r["witness"], 60) or ":" in r["witness"] or not text(r["of"], 60): return "a witness and its origin are short names; a witness has no «:» in it"
        if sum(k in r for k in ("p", "reference", "measure")) > 1: return "a witness is believed in one way: p, reference or measure"
        if r["witness"] in OWN: return f"the witness «{r['witness']}» is the model's own: every store knows it, and no event declares it"
        if "p" in r and not (num(r["p"]) and 0.5 <= r["p"] <= 1.0): return "a declared reliability lies between 0.5 (weighs nothing) and 1 (certain)"
        if "reference" in r and r["reference"] is not True: return "reference is true or is not written"
        if "measure" in r and r["measure"] not in MEASURES: return f"measure is one of: {', '.join(MEASURES)}"
        if "exact" in r and not (r.get("measure") == "ways" and isinstance(r["exact"], list) and all(text(w, 80) for w in r["exact"]) and len(set(r["exact"])) == len(r["exact"])): return "exact is a list of the ways read exactly, each once, for a witness measured by its ways"
        return None if text(r.get("how", "-")) else "how is a line of text"
    if t == "claim":
        bad = only(r, ("thing", "concept", "value", "key", "witness", "stage"), ("said", "sign", "way", "p", "evidence", "valid"))
        if bad: return bad
        if "valid" in r and not period(r["valid"]): return "valid is {\"from\": a date, \"to\": a date or \"open\"}: one of the two at least, the end not before the beginning"
        if not value(r["value"]): return "a value is one of: {\"thing\": T}, {\"date\": \"1856-08-27\"}, {\"number\": \"1055.5\"}, {\"range\": [\"1914\", \"1918\"]}, {\"text\": \"...\"}"
        ev = r.get("evidence", [{"thing": "-", "passage": 0}])
        if not isinstance(ev, list) or not ev or not all(isinstance(x, dict) and set(x) == {"thing", "passage"} and text(x["thing"], 200) and isinstance(x["passage"], int) and not isinstance(x["passage"], bool) and 0 <= x["passage"] <= MOST for x in ev):
            return "evidence is a list of {\"thing\": T, \"passage\": its number in the text of the thing, from 0}"
        if not text(r["thing"], 200) or not text(r["concept"], 80) or not text(r["key"]) or not text(r["witness"], 60) or not text(r["stage"], 120): return "thing, concept, key, witness and stage are short lines of text"
        if not isinstance(r.get("said", ""), str) or len(r.get("said", "")) > 4000: return "said is the text of the source"
        if type(r.get("sign", 1)) is not int or r.get("sign", 1) not in (1, -1): return "sign is 1 (it is so) or -1 (it is not so)"
        if "way" in r and not text(r["way"], 80): return "a way is a short line of text"
        if "p" in r and not (num(r["p"]) and LEAST <= r["p"] <= 1.0): return f"p lies between {LEAST} and 1"
        return None
    if t == "form":
        bad = only(r, ("lang", "surface", "readings"))
        if bad: return bad
        if not text(r["lang"], 8) or not text(r["surface"], 60) or r["surface"] != r["surface"].lower() or not r["surface"].isalpha(): return "a form is one word of small letters, of a language"
        rd = r["readings"]
        if not isinstance(rd, list) or not rd or not all(isinstance(x, dict) and only({"type": 0, **x}, ("use", "target"), ("agree",)) is None and x["use"] in USES and x["target"] in TARGETS and agree(x.get("agree", {})) for x in rd):
            return f"a reading has a use ({', '.join(USES)}), a target ({', '.join(TARGETS)}) and, when known, agree: gender ({', '.join(GENDERS)}), number ({', '.join(NUMBERS)})"
        return None
    if t == "referent":
        bad = only(r, ("thing", "lang"), ("kinds", "agree"))
        if bad: return bad
        if not text(r["thing"], 200) or not text(r["lang"], 8): return "a referent is a thing, in a language"
        k = r.get("kinds", [])
        if not isinstance(k, list) or not all(x in REFKINDS for x in k) or len(set(k)) != len(k): return f"kinds are of: {', '.join(REFKINDS)}"
        if not agree(r.get("agree", {})) or not (k or r.get("agree")): return f"a referent says what the thing is, or how it is pointed at: gender ({', '.join(GENDERS)}), number ({', '.join(NUMBERS)})"
        return None
    if t == "dialog":
        bad = only(r, ("stage", "dialog", "turns"))
        if bad: return bad
        if not text(r["stage"], 120) or not text(r["dialog"], 200): return "a dialog has a stage and a name"
        ts = r["turns"]
        if not isinstance(ts, list) or not ts: return "a dialog has turns"
        for i, x in enumerate(ts):
            if not isinstance(x, dict): return "a turn is an object"
            bad = only({"type": 0, **x}, ("q", "key"), ("subject", "concept", "shape", "from", "full"))
            if bad: return f"turn {i + 1}: {bad}"
            if not text(x["q"]) or not (x["key"] == "?" or (text(x["key"]) and all(mark.kind(w) is not None for w in x["key"].split("|")))): return f"turn {i + 1}: a question, and a key of kb/mark.py or «?» (the right answer is to ask back)"
            if any(x.get(k) is not None and not text(x[k], 200) for k in ("subject", "concept", "full")) or x.get("shape") not in (None,) + KINDS: return f"turn {i + 1}: subject, concept and the question in full are short lines of text; shape is a kind of a concept"
            f = x.get("from", {})
            if not isinstance(f, dict) or any(k not in ("subject", "concept") for k in f) or not all(origin(o, i) for o in f.values()): return f"turn {i + 1}: from says where the subject and the concept are from: \"current\", or [an earlier turn, one of: {', '.join(SLOTS)}]"
            if isinstance(f.get("concept"), list) and f["concept"][1] != "concept" or isinstance(f.get("subject"), list) and f["subject"][1] == "concept": return f"turn {i + 1}: a subject is from a subject or an answer, a concept from a concept"
        return None
    if t == "construction":                          # a run of words of the language with one place for a thing: the bonds that lead from that thing to the thing the run means
        bad = only(r, ("lang", "match", "emit"), ("is", "class"))
        if bad: return bad
        m = r["match"]; e = r["emit"]; k = r.get("is", [])
        if not isinstance(k, list) or not all(x in REFKINDS for x in k) or len(set(k)) != len(k) or ("is" in r and not k): return f"is: what the thing in the place is, of: {', '.join(REFKINDS)}"
        if "class" in r and (not text(r["class"], 60) or r["class"] != r["class"].lower() or r["emit"]): return "class: the noun of the class in its dictionary form, small letters; only where the run has no bond"
        if not text(r["lang"], 8) or not isinstance(m, list) or m.count(SLOT) != 1 or len(m) < 2 or len(m) > 12 or not all(x == SLOT or (text(x, 60) and x == x.lower() and re.fullmatch(r"[\w'-]+", x)) for x in m):
            return f"match is a list of words in small letters with one «{SLOT}» for the thing"
        if m[0] == SLOT: return f"match begins with a word, not with «{SLOT}»: the reader of nested questions finds a run by its first word (kb/compose.py), and a run that begins with the place of the thing would be poured and never used"
        if not isinstance(e, list) or len(e) > DEEP or not all(text(x, 200) for x in e): return f"emit is the bonds from the thing outwards, up to {DEEP}; none - the run means the very thing (a noun of its class before a name)"
        return None
    if t == "composition":                           # a nested question with its chain: the lesson and the measure of kb/compose.py
        bad = only(r, ("stage", "q", "reading", "key"), ("anchor", "steps"))
        if bad: return bad
        if not text(r["stage"], 120) or not text(r["q"]) or r["reading"] not in READINGS: return f"a composition has a stage, a question and a reading ({', '.join(READINGS)})"
        if not text(r["key"]) or any(mark.kind(w) is None for w in r["key"].split("|")): return "the key has a way that is neither a name, a number nor a range (kb/mark.py)"
        if r["reading"] == "unsupported": return None if "anchor" not in r and "steps" not in r else "an unsupported question has no chain"
        st = r.get("steps")
        if not text(r.get("anchor"), 200) or not isinstance(st, list) or not all(isinstance(x, dict) and only({"type": 0, **x}, ("concept",), ("thing",)) is None and text(x["concept"], 200) and ("thing" not in x or text(x["thing"], 200)) for x in st):
            return "a composition has an anchor (a thing) and steps: {concept, and the thing it leads to}"
        if (r["reading"] == "flat") != (len(st) == 1) or not 1 <= len(st) <= DEEP or any("thing" not in x for x in st[:-1]): return f"a flat question has one step, a chain two to {DEEP}; every step but the last leads to a thing"
        return None
    bad = only(r, ("question", "stage"), ("key", "verdict"))
    if bad: return bad
    if not text(r["question"]) or not text(r["stage"], 120): return "a question and a stage are short lines of text"
    if ("key" in r) == ("verdict" in r): return "a lesson has a key, or a verdict, not both"
    if "verdict" in r: return None if r["verdict"] in ("good", "bad") else "a verdict is good or bad"
    if not text(r["key"]) or any(mark.kind(w) is None for w in r["key"].split("|")): return "the key has a way that is neither a name, a number nor a range (kb/mark.py)"
    return None
def check(e):                                        # -> what is wrong with an event, or None
    if not isinstance(e, dict): return "an event is an object"
    odd = [k for k in e if k not in ("id", "op", "target", "origin", "record", "schema")]
    if odd: return f"the key «{odd[0]}» is not of an event"
    if e.get("schema", SCHEMA) != SCHEMA: return f"the template is of the version {SCHEMA}"
    if not text(e.get("id"), 300): return "an event has an id"
    if e.get("op") not in OPS: return f"op is one of: {', '.join(OPS)}"
    o = e.get("origin")
    if not isinstance(o, dict) or not text(o.get("source"), 120) or any(k not in ORIGIN or (k != "derived_from" and not text(v, 300)) for k, v in o.items()): return f"origin names its source; its keys are: {', '.join(ORIGIN)}"
    if "derived_from" in o:
        r = e.get("record")
        if not isinstance(r, dict) or r.get("type") != "field" or not labels(o["derived_from"]):
            return "derived_from lists distinct publishers of a field"
    if (e["op"] == "assert") == ("target" in e): return "replace and withdraw name their target; assert has none"
    if "target" in e and (not text(e["target"], 300) or e["target"] == e["id"]): return "the target is the id of another event"
    if (e["op"] == "withdraw") == ("record" in e): return "assert and replace carry a record; withdraw has none"
    return record(e["record"]) if "record" in e else None
def digest(e):                                       # what an event says, in 8 bytes: the same event poured again is known by it
    return hashlib.blake2b(json.dumps([e["op"], e.get("target"), e["origin"], e.get("record")], ensure_ascii=False, sort_keys=True).encode("utf-8"), digest_size=8).digest()
def same(e, d):                                      # is e the event of the digest d? An event that breaks the template of today may be one a store took under an older one
    try: return d is not None and digest(e) == bytes(d)
    except (KeyError, TypeError, AttributeError, ValueError): return False
class Bad(Exception): pass
def read(path, known=None):                          # a file of events -> (line number, event); a line that breaks the template stops the reading. known(e): the store holds this very event already - it is read as it is
    with open(path, encoding="utf-8") as f:
        for n, l in enumerate(f, 1):
            if not l.strip(): continue
            try: e = json.loads(l)
            except ValueError as x: raise Bad(f"{path}, line {n}: not JSON ({x})")
            why = check(e)
            if why and not (known and known(e)): raise Bad(f"{path}, line {n}: {why}\n  {l.strip()[:300]}")
            yield n, e
def event(id, source, record=None, op="assert", target=None, **origin):      # one line of a file of events, as the tools of the teacher write it
    e = {"id": id, "op": op}
    if target is not None: e["target"] = target
    e["origin"] = {"source": source, **{k: v for k, v in origin.items() if v is not None}}
    if record is not None: e["record"] = record
    return json.dumps(e, ensure_ascii=False) + "\n"
def selftest():
    o = {"source": "t"}; ok = lambda r, **k: check({"id": "a", "op": "assert", "origin": o, "record": r, **k})
    assert ok({"type": "thing", "thing": "t:1", "title": "Рим"}) is None and ok({"type": "thing", "thing": "t:1"}) and ok({"type": "thing", "thing": "t:1", "title": "Рим", "x": 1})
    tx = lambda p, so: ok({"type": "text", "thing": "t:1", "passages": p, "sorts": so})
    assert tx([["Так."]], [["w"]]) is None and tx([[]], [[]]) and tx([["a\nb"]], [["--"]]) and ok({"type": "text", "thing": "t:1", "passages": [["Так."]]})
    assert tx([["Рим у 753 році."]], [["N-yw"]]) is None and tx([["Рим у 753 році."]], [["N-y"]]) and tx([["Рим у 753 році."]], [["N-yx"]]) and tx([["Рим.", "Так."]], [["N"]])
    assert ok({"type": "names", "thing": "t:1", "names": {"рим": 3}}) is None and ok({"type": "names", "thing": "t:1", "names": {"Рим": 3}}) and ok({"type": "names", "thing": "t:1", "names": {"рим": 0}})
    assert ok({"type": "links", "thing": "t:1", "to": {"t:2": 1}}) is None and ok({"type": "links", "thing": "t:1", "to": {}})
    assert ok({"type": "names", "thing": "t:1", "names": {"рим": MOST}}) is None and ok({"type": "names", "thing": "t:1", "names": {"рим": MOST + 1}}) and ok({"type": "links", "thing": "t:1", "to": {"t:2": MOST + 1}})      # a count the store can hold
    assert ok({"type": "concept", "concept": "столиця", "kind": "name"}) is None and ok({"type": "concept", "concept": "столиця", "kind": "date"}) and ok({"type": "concept", "concept": IS, "kind": "word"})
    assert ok({"type": "concept", "concept": "місце", "kind": "name", "changes": True}) is None and ok({"type": "concept", "concept": "місце", "kind": "name", "changes": True, "many": True}) and ok({"type": "concept", "concept": "місце", "kind": "name", "changes": 1})
    assert ok({"type": "witness", "witness": "book", "of": "book"}) is None and ok({"type": "witness", "witness": "a:b", "of": "book"}) and ok({"type": "witness", "witness": "b", "of": "b", "p": 0.2})
    assert ok({"type": "witness", "witness": "b", "of": "b", "p": 1, "reference": True}) and ok({"type": "witness", "witness": "b", "of": "b", "measure": "ways", "exact": ["{{x}}"]}) is None
    c = {"type": "claim", "thing": "t:1", "concept": "столиця", "value": {"thing": "t:2"}, "key": "Рим", "witness": "book", "stage": "book:1"}
    assert ok(c) is None and ok({**c, "sign": 0}) and ok({**c, "value": {"thing": "t:2", "text": "x"}}) and ok({**c, "p": 0}) and ok({**c, "value": {"text": "рим"}, "sign": -1, "p": 0.9, "way": "w", "said": "Рим, Італія"}) is None
    assert ok({**c, "value": {"date": "1856-08-27"}}) is None and ok({**c, "value": {"date": "1856-13"}}) and ok({**c, "value": {"number": "1055.5"}}) is None and ok({**c, "value": {"number": "1 055"}})
    assert ok({**c, "value": {"range": ["1914", "1918"]}}) is None and ok({**c, "value": {"range": ["1918", "1914"]}}) and ok({**c, "value": {"year": "1856"}})
    assert held({"date": "1856-08-27"}, "year") == "1856" and held({"date": "-0044-03"}, "year") == "-44" and held({"date": "1856"}, "num") is None and held({"number": "1055.50"}, "num") == "1055.5"
    assert held({"number": "007"}, "num") == "7" and held({"range": ["1914", "1918.0"]}, "num") == "1914..1918" and held({"thing": "t:2"}, "year") is None and held({"text": " Рим  Вічний "}, "name") == "рим вічний"
    assert ok({**c, "valid": {"from": "1991-12-05", "to": "1994-07-19"}}) is None and ok({**c, "valid": {"from": "2019", "to": "open"}}) is None and ok({**c, "valid": {"to": "1918"}}) is None and ok({**c, "valid": {}}) and ok({**c, "valid": {"from": "2005", "to": "1994"}}) and ok({**c, "valid": {"since": "1991"}})
    K = {"from": "1991-12-05", "to": "1994-07-19"}; assert [covers(K, d) for d in ("1990", "1991", "1992", "1993-03", "1994", "1994-07-19", "1994-07-18", "1995")] == ["no", "part", "yes", "yes", "part", "no", "yes", "no"]
    assert covers(None, "1992") == "unknown" and covers({"from": "2019", "to": "open"}, "2030") == "yes" and covers({"from": "2019"}, "2030") == "part" and covers({"to": "1918"}, "1900") == "part" and covers({"to": "1918"}, "1919") == "no" and covers({"from": "-0044", "to": "0014"}, "-0030") == "yes" and covers({"from": "1994", "to": "2005"}, "1994") == "part"
    assert eve(20000301) == 20000229 and eve(19000301) == 19000228 and eve(20000101) == 19991231 and eve(20001301) == 20001231 and eve(20000216) == 20000215 and covers({"from": "2000-02", "to": "open"}, "2000-02-29") == "yes" and covers({"from": "2000-02", "to": "open"}, "2000-02-28") == "part" and covers({"from": "1999", "to": "open"}, "1999-12-31") == "yes" and covers({"to": "2010-02"}, "2010-02-28") == "no" and covers({"to": "2010-02"}, "2010-02-27") == "part"      # the day before a day is found by the calendar: on the last day of February every beginning in February has come
    assert ok({**c, "evidence": [{"thing": "t:1", "passage": 0}]}) is None and ok({**c, "evidence": []}) and ok({**c, "evidence": [{"thing": "t:1", "passage": -1}]}) and ok({**c, "evidence": [{"thing": "t:1"}]}) and ok({**c, "evidence": [{"thing": "t:1", "passage": MOST + 1}]})
    assert ok({"type": "lesson", "question": "Де?", "key": "Рим|Roma", "stage": "exp:1"}) is None and ok({"type": "lesson", "question": "Де?", "key": "1..", "stage": "s"}) and ok({"type": "lesson", "question": "Де?", "verdict": "good", "stage": "s"}) is None
    assert ok({"type": "lesson", "question": "Де?", "key": "Рим", "verdict": "bad", "stage": "s"}) and ok({"type": "lesson", "question": "Де?", "stage": "s"})
    assert check({"id": "b", "op": "withdraw", "target": "a", "origin": o}) is None and check({"id": "b", "op": "withdraw", "origin": o}) and check({"id": "b", "op": "withdraw", "target": "a", "origin": o, "record": c})
    assert check({"id": "b", "op": "replace", "target": "a", "origin": o, "record": c}) is None and check({"id": "b", "op": "replace", "target": "b", "origin": o, "record": c}) and ok(c, target="x")
    assert check({"id": "a", "op": "assert", "origin": {}, "record": c}) and check({"id": "a", "op": "assert", "origin": {"source": "t", "page": "3"}, "record": c}) and check({"id": "a", "op": "say", "origin": o, "record": c})
    fm = lambda **k: ok({"type": "form", "lang": "uk", "surface": "її", "readings": [{"use": "possessor", "target": "entity", "agree": {"gender": ["f"], "number": ["sg"]}}], **k})
    assert fm() is None and fm(surface="Її") and fm(surface="у неї") and fm(readings=[]) and fm(readings=[{"use": "ask", "target": "place"}]) is None and fm(readings=[{"use": "ask", "target": "city"}]) and fm(readings=[{"use": "ask", "target": "place", "agree": {"gender": ["x"]}}])
    rf = lambda **k: ok({"type": "referent", "thing": "t:1", "lang": "uk", **k})
    assert rf(kinds=["person"], agree={"gender": ["m"], "number": ["sg"]}) is None and rf(kinds=["place"]) is None and rf() and rf(kinds=["king"]) and rf(agree={"gender": []}) and rf(agree={"gender": ["m", "n"]}) is None
    tn = lambda **k: {"q": "Де?", "key": "Рим", "subject": "t:1", "concept": "столиця", **k}; dg = lambda *t: ok({"type": "dialog", "stage": "s", "dialog": "d", "turns": list(t)})
    assert dg(tn(), tn(**{"from": {"subject": [0, "answer"], "concept": "current"}})) is None and dg() and dg(tn(**{"from": {"subject": [0, "subject"]}})) and dg(tn(), tn(**{"from": {"subject": [1, "subject"]}})) and dg(tn(), tn(**{"from": {"concept": [0, "answer"]}}))
    assert dg(tn(key="?", subject=None, concept=None)) is None and dg(tn(key="1..")) and dg(tn(shape="year")) is None and dg(tn(shape="place")) and dg(tn(), tn(**{"from": {"subject": "current", "concept": [0, "concept"]}}, full="Де Рим?")) is None
    cn = lambda **k: ok({"type": "construction", "lang": "uk", "match": ["автора", "*"], "emit": ["автор"], **k})
    assert cn() is None and cn(match=["автора"]) and cn(match=["Автора", "*"]) and cn(match=["*", "*", "x"]) and cn(emit=[]) is None and cn(emit=[], **{"is": ["work"]}) is None and cn(emit=[], **{"is": ["work"], "class": "роман"}) is None and cn(**{"class": "роман"}) and cn(emit=[], **{"class": "Роман"}) and cn(**{"is": ["film"]}) and cn(emit=["a", "b", "c", "d"]) and cn(match=["країни", "де", "народився", "*"], emit=["місце народження", "країна"]) is None and cn(match=["у якій", "*"]) and "never used" in cn(match=["*", "автора"]) and cn(match=["твір", "*", "автора"]) is None
    cp = lambda **k: ok({"type": "composition", "stage": "s", "q": "Хто батько автора «Кобзаря»?", "reading": "chain", "key": "Шевченк", "anchor": "t:3", "steps": [{"concept": "автор", "thing": "t:1"}, {"concept": "батько"}], **k})
    assert cp() is None and cp(reading="flat") and cp(reading="flat", steps=[{"concept": "автор"}]) is None and cp(steps=[{"concept": "автор"}, {"concept": "батько"}]) and cp(key="1..") and cp(reading="deep")
    assert ok({"type": "composition", "stage": "s", "q": "Скільки?", "reading": "unsupported", "key": "3"}) is None and cp(reading="unsupported")
    assert rf(kinds=[[]]) and rf(kinds=[{}]) and rf(agree={"gender": [[]]}) and cn(**{"is": [["work"]]}) and fm(readings=[{"use": "ask", "target": "place", "agree": {"number": [{}]}}])      # a list or an object in the place of a word is refused as any other fault
    assert ok({**c, "value": {"date": "2001-02-31"}}) and ok({**c, "value": {"date": "2001-02-29"}}) and ok({**c, "value": {"date": "2000-02-29"}}) is None and ok({**c, "value": {"date": "1900-02-29"}}) and ok({**c, "value": {"date": "2001-04-31"}}) and ok({**c, "valid": {"from": "1991-02-30"}}) and ok({**c, "value": {"date": "-0044-03-15"}}) is None      # a day the calendar has
    assert ok({**c, "p": True}) and ok({**c, "sign": True}) and ok({**c, "sign": 1.0}) and ok({**c, "sign": -1}) is None and ok({"type": "witness", "witness": "b", "of": "b", "p": True}) and fm(surface="a!") and fm(surface="a1") and fm(surface="a_b")      # true is no number; a form is letters
    assert ok({**c, "value": {"range": ["9007199254740993", "9007199254740992"]}}) and ok({**c, "value": {"range": ["9007199254740992", "9007199254740993"]}}) is None and ok({**c, "value": {"range": ["1.5", "1.50"]}}) is None      # large numbers are compared exactly
    assert ok({"type": "witness", "witness": OWN[0], "of": "x", "p": 1}) and ok({**c, "witness": OWN[0]}) is None      # the model's own witness is declared by no event, and says claims
    assert ok({"type": "witness", "witness": "b", "of": "b", "measure": "ways", "exact": ["x", "x"]}) and ok({**c, "p": LEAST}) is None and ok({**c, "p": LEAST / 2}) and ok({**c, "p": 1e-310})      # a way is exact once; a reliability the measure has no use for
    a = json.loads(event("a", "t", c, doc="7")); assert same(a, digest(a)) and not same(a, None) and not same({"id": "a"}, digest(a)); b = json.loads(event("a", "t", dict(reversed(list(c.items()))), doc="7")); assert check(a) is None and digest(a) == digest(b) and digest(a) != digest(json.loads(event("a", "t", {**c, "key": "Рим."}, doc="7")))
    print("typed: the template holds")
if __name__ == "__main__":
    if len(sys.argv) < 2: selftest()
    for f in sys.argv[1:]:
        n = {}
        try:
            for _, e in read(f): k = e["record"]["type"] if "record" in e else "-"; n[(e["op"], k)] = n.get((e["op"], k), 0) + 1
        except Bad as x: sys.exit(str(x))
        print(f"{f}: {sum(n.values())} events; " + ", ".join(f"{op} {k} {v}" for (op, k), v in sorted(n.items())))
