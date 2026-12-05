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
#   origin  where it comes from: "source" (who speaks: "ukwiki", "a book"), and when they are known "doc" (the page),
#           "rev" (its version), "at" (the place in it), "by" (the tool that read it), "ver" (the version of the tool).
#
# A record is one of:
#   thing    {"type": "thing", "thing": "ukwiki:42", "title": "Чорна рада (фільм)", "label": "Чорна рада"}
#            a thing the model can speak of. "thing" is its name for ever; the title tells it from its namesakes,
#            the label is how it is said in an answer.
#   text     {"type": "text", "thing": T, "passages": [["A sentence.", "One more."], ["The next passage."]]}
#            what is written about the thing, cut by the teacher into passages and sentences. One text for a thing.
#   names    {"type": "names", "thing": T, "names": {"кобзар": 12, "тарас шевченко": 340}}
#            by which words people mean the thing, and how many times; small letters.
#   links    {"type": "links", "thing": T, "to": {"ukwiki:7": 3}}
#            which things its text points at, and how many times.
#   concept  {"type": "concept", "concept": "дата народження", "kind": "year"}
#            a named bond a thing may have. kind: year | num | name | word. "many": true - it holds several values at once.
#   witness  {"type": "witness", "witness": "card", "of": "card", ...}
#            who says the claims, and what it is made of ("of": the origin: two witnesses of one origin read one text).
#            How it is believed is one of:
#              "p": 0.9            declared (1 = certain)
#              "reference": true   the witness the others are measured against; itself measured by the exact ways
#              "measure": "ways"   every way of saying is measured apart against the reference; "exact": [ways read exactly]
#              "measure": "lines"  every claim carries its own "p"
#              "measure": "marks"  it says marks only, and a mark is not judged
#              (nothing)           measured as a whole against the reference
#   claim    {"type": "claim", "thing": T, "concept": C, "value": {"thing": T2} or {"text": "1856"}, "key": "1856",
#             "said": "27 серпня 1856", "sign": 1, "witness": W, "way": "{{дн}}", "p": 0.97, "stage": "school"}
#            a witness says the bond holds (sign 1) or does not (sign -1). value: the thing it leads to, or the value
#            in the one writing that tells it from the other values. key: the answer as it is said. said: as the source
#            wrote it. stage: the lesson it belongs to; a stage can be left out and let back as a whole.
#            The concept "це" is a mark: a word by which the thing is told from its namesakes.
#   lesson   {"type": "lesson", "question": "Хто зняв «Титанік»?", "key": "Кемерон", "stage": "exp:lessons"}
#            a question and what the teacher takes for the right answer (a key of kb/mark.py); or "verdict": "good" | "bad"
#            on the answer the model gives now.
#
# usage: python3 kb/typed.py FILE [FILE ...]    is every line an event of the template? how many of each kind
import sys, os, re, json, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mark
SCHEMA = 1; OPS = ("assert", "replace", "withdraw"); KINDS = ("year", "num", "name", "word"); IS = "це"
TYPES = ("thing", "text", "names", "links", "concept", "witness", "claim", "lesson"); MEASURES = ("ways", "lines", "marks")
ORIGIN = ("source", "doc", "rev", "at", "by", "ver"); NUMBER = re.compile(r"\d[\d   ]*(?:[.,]\d+)?")
def text(x, most=400): return isinstance(x, str) and bool(x.strip()) and len(x) <= most and "\n" not in x and "\t" not in x
def counts(x): return isinstance(x, dict) and bool(x) and all(text(k) and isinstance(v, int) and not isinstance(v, bool) and v > 0 for k, v in x.items())
def only(r, must, may=()):                           # the record has the keys it must have and no key it may not
    lost = [k for k in must if k not in r]; odd = [k for k in r if k not in must and k not in may and k != "type"]
    return f"the key «{lost[0]}» is missing" if lost else f"the key «{odd[0]}» is not of this record" if odd else None
def record(r):                                       # -> what is wrong with a record, or None
    if not isinstance(r, dict) or r.get("type") not in TYPES: return f"the type of a record is one of: {', '.join(TYPES)}"
    t = r["type"]
    if t == "thing":
        return only(r, ("thing", "title"), ("label",)) or (None if text(r["thing"], 200) and text(r["title"]) and text(r.get("label", r["title"])) else "thing, title and label are short lines of text")
    if t == "text":
        bad = only(r, ("thing", "passages"))
        if bad: return bad
        p = r["passages"]
        if not isinstance(p, list) or not p or not all(isinstance(x, list) and x and all(isinstance(s, str) and s.strip() and "\n" not in s for s in x) for x in p): return "passages are lists of sentences, none of them empty"
        return None if text(r["thing"], 200) else "the thing has no name"
    if t == "names": return only(r, ("thing", "names")) or (None if text(r["thing"], 200) and counts(r["names"]) and all(k == k.lower() for k in r["names"]) else "names: {a name in small letters: how many times}")
    if t == "links": return only(r, ("thing", "to")) or (None if text(r["thing"], 200) and counts(r["to"]) else "to: {a thing: how many times}")
    if t == "concept":
        return only(r, ("concept", "kind"), ("many",)) or (None if text(r["concept"], 80) and r["concept"] != IS and r["kind"] in KINDS and isinstance(r.get("many", False), bool) else f"a concept has a name and a kind, one of: {', '.join(KINDS)}")
    if t == "witness":
        bad = only(r, ("witness", "of"), ("p", "reference", "measure", "exact", "how"))
        if bad: return bad
        if not text(r["witness"], 60) or ":" in r["witness"] or not text(r["of"], 60): return "a witness and its origin are short names; a witness has no «:» in it"
        if sum(k in r for k in ("p", "reference", "measure")) > 1: return "a witness is believed in one way: p, reference or measure"
        if "p" in r and not (isinstance(r["p"], (int, float)) and 0.5 <= r["p"] <= 1.0): return "a declared reliability lies between 0.5 (weighs nothing) and 1 (certain)"
        if "reference" in r and r["reference"] is not True: return "reference is true or is not written"
        if "measure" in r and r["measure"] not in MEASURES: return f"measure is one of: {', '.join(MEASURES)}"
        if "exact" in r and not (r.get("measure") == "ways" and isinstance(r["exact"], list) and all(text(w, 80) for w in r["exact"])): return "exact is a list of the ways read exactly, for a witness measured by its ways"
        return None if text(r.get("how", "-")) else "how is a line of text"
    if t == "claim":
        bad = only(r, ("thing", "concept", "value", "key", "witness", "stage"), ("said", "sign", "way", "p"))
        if bad: return bad
        v = r["value"]
        if not isinstance(v, dict) or len(v) != 1 or next(iter(v)) not in ("thing", "text") or not text(next(iter(v.values()))): return "a value is {\"thing\": T} or {\"text\": \"...\"}"
        if not text(r["thing"], 200) or not text(r["concept"], 80) or not text(r["key"]) or not text(r["witness"], 60) or not text(r["stage"], 120): return "thing, concept, key, witness and stage are short lines of text"
        if not isinstance(r.get("said", ""), str) or len(r.get("said", "")) > 4000: return "said is the text of the source"
        if r.get("sign", 1) not in (1, -1): return "sign is 1 (it is so) or -1 (it is not so)"
        if "way" in r and not text(r["way"], 80): return "a way is a short line of text"
        if "p" in r and not (isinstance(r["p"], (int, float)) and 0.0 < r["p"] <= 1.0): return "p lies above 0, up to 1"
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
    if not isinstance(o, dict) or not text(o.get("source"), 120) or any(k not in ORIGIN or not text(v, 300) for k, v in o.items()): return f"origin names its source; its keys are: {', '.join(ORIGIN)}"
    if (e["op"] == "assert") == ("target" in e): return "replace and withdraw name their target; assert has none"
    if "target" in e and (not text(e["target"], 300) or e["target"] == e["id"]): return "the target is the id of another event"
    if (e["op"] == "withdraw") == ("record" in e): return "assert and replace carry a record; withdraw has none"
    return record(e["record"]) if "record" in e else None
def digest(e):                                       # what an event says, in 8 bytes: the same event poured again is known by it
    return hashlib.blake2b(json.dumps([e["op"], e.get("target"), e["origin"], e.get("record")], ensure_ascii=False, sort_keys=True).encode("utf-8"), digest_size=8).digest()
class Bad(Exception): pass
def read(path):                                      # a file of events -> (line number, event); a line that breaks the template stops the reading
    with open(path, encoding="utf-8") as f:
        for n, l in enumerate(f, 1):
            if not l.strip(): continue
            try: e = json.loads(l)
            except ValueError as x: raise Bad(f"{path}, line {n}: not JSON ({x})")
            why = check(e)
            if why: raise Bad(f"{path}, line {n}: {why}\n  {l.strip()[:300]}")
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
    assert ok({"type": "text", "thing": "t:1", "passages": [["Так."]]}) is None and ok({"type": "text", "thing": "t:1", "passages": [[]]}) and ok({"type": "text", "thing": "t:1", "passages": [["a\nb"]]})
    assert ok({"type": "names", "thing": "t:1", "names": {"рим": 3}}) is None and ok({"type": "names", "thing": "t:1", "names": {"Рим": 3}}) and ok({"type": "names", "thing": "t:1", "names": {"рим": 0}})
    assert ok({"type": "links", "thing": "t:1", "to": {"t:2": 1}}) is None and ok({"type": "links", "thing": "t:1", "to": {}})
    assert ok({"type": "concept", "concept": "столиця", "kind": "name"}) is None and ok({"type": "concept", "concept": "столиця", "kind": "date"}) and ok({"type": "concept", "concept": IS, "kind": "word"})
    assert ok({"type": "witness", "witness": "book", "of": "book"}) is None and ok({"type": "witness", "witness": "a:b", "of": "book"}) and ok({"type": "witness", "witness": "b", "of": "b", "p": 0.2})
    assert ok({"type": "witness", "witness": "b", "of": "b", "p": 1, "reference": True}) and ok({"type": "witness", "witness": "b", "of": "b", "measure": "ways", "exact": ["{{x}}"]}) is None
    c = {"type": "claim", "thing": "t:1", "concept": "столиця", "value": {"thing": "t:2"}, "key": "Рим", "witness": "book", "stage": "book:1"}
    assert ok(c) is None and ok({**c, "sign": 0}) and ok({**c, "value": {"thing": "t:2", "text": "x"}}) and ok({**c, "p": 0}) and ok({**c, "value": {"text": "рим"}, "sign": -1, "p": 0.9, "way": "w", "said": "Рим, Італія"}) is None
    assert ok({"type": "lesson", "question": "Де?", "key": "Рим|Roma", "stage": "exp:1"}) is None and ok({"type": "lesson", "question": "Де?", "key": "1..", "stage": "s"}) and ok({"type": "lesson", "question": "Де?", "verdict": "good", "stage": "s"}) is None
    assert ok({"type": "lesson", "question": "Де?", "key": "Рим", "verdict": "bad", "stage": "s"}) and ok({"type": "lesson", "question": "Де?", "stage": "s"})
    assert check({"id": "b", "op": "withdraw", "target": "a", "origin": o}) is None and check({"id": "b", "op": "withdraw", "origin": o}) and check({"id": "b", "op": "withdraw", "target": "a", "origin": o, "record": c})
    assert check({"id": "b", "op": "replace", "target": "a", "origin": o, "record": c}) is None and check({"id": "b", "op": "replace", "target": "b", "origin": o, "record": c}) and ok(c, target="x")
    assert check({"id": "a", "op": "assert", "origin": {}, "record": c}) and check({"id": "a", "op": "assert", "origin": {"source": "t", "page": "3"}, "record": c}) and check({"id": "a", "op": "say", "origin": o, "record": c})
    a = json.loads(event("a", "t", c, doc="7")); b = json.loads(event("a", "t", dict(reversed(list(c.items()))), doc="7")); assert check(a) is None and digest(a) == digest(b) and digest(a) != digest(json.loads(event("a", "t", {**c, "key": "Рим."}, doc="7")))
    print("typed: the template holds")
if __name__ == "__main__":
    if len(sys.argv) < 2: selftest()
    for f in sys.argv[1:]:
        n = {}
        try:
            for _, e in read(f): k = e["record"]["type"] if "record" in e else "-"; n[(e["op"], k)] = n.get((e["op"], k), 0) + 1
        except Bad as x: sys.exit(str(x))
        print(f"{f}: {sum(n.values())} events; " + ", ".join(f"{op} {k} {v}" for (op, k), v in sorted(n.items())))
