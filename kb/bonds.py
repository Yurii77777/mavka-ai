# bonds.py - the bonds are drawn from the cells of the sources by a fixed algorithm. No model reads anything here.
#
# The store of the world (kb/world.py) keeps every cell a source has about a thing (the record "field" of kb/typed.py:
# a card, a field, the value laid out in items) and what the name of a field means (the record "means": a concept, a
# witness, a stage). A claim is what the two say together:
#   - a field whose name means a concept says that concept of its thing, by the witness of the line;
#   - the kind of the concept takes the item it can hold: a year takes the first item that reads as a date; a number the
#     first that reads as a number; a name and a word the first item that names a thing, or with none the first item
#     that has a letter and is no date;
#   - a concept that holds several values at once takes every item it can hold, a value once;
#   - a concept of one value takes it from the first field of the thing that gives one (the order the fields came in):
#     a witness does not say one thing twice, and does not say two things where one holds;
#   - a witness that is measured by its ways says the name of the field as the way: every field is measured apart.
# The claims are written as events of the template, every one with the field it stands on ("at" of its origin), and go
# into the store by the loader as every claim does. A claim of an earlier drawing that the cells and the lines say no
# more is taken back by an event. The name of a claim is made of what it says: a claim said again changes nothing.
#
# usage: python3 -I kb/bonds.py STORE OUT.jsonl     the store is read; the events are written to OUT (then: kb/pour.py STORE TOK OUT)
#        python3 -I kb/bonds.py                     checks the algorithm
import sys, os, re, json, time, hashlib
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import typed
import provenance
BY = "kb/bonds.py"; VER = "1"; MARK = "/bond/"; AGAIN = "/again"; LETTER = re.compile(r"[^\W\d_]")
def takes(values, kind, many):                       # the items of a field a concept of this kind can hold, in their order -> [(value, key, said)]
    # A joint observation with unresolved conditions cannot license an
    # unconditional claim, even if another item supplies a precise value.
    if any(x.get("qualifiers") for x in values):
        return []
    if kind == "year": out = [({"date": x["date"]}, x) for x in values if "date" in x]
    elif kind == "num": out = [({"number": x["number"]}, x) for x in values if "number" in x]
    else:
        out = [({"thing": x["thing"]} if "thing" in x else {"text": x["said"]}, x) for x in values if "thing" in x or ("date" not in x and LETTER.search(x["said"]))]
        if not many: out = [y for y in out if "thing" in y[0]][:1] or out      # one value: the first item that names a thing; with none, the first that is words
    if not many: out = out[:1]
    return [(v, typed.held(v, kind) if kind in ("year", "num") else x["said"], x["said"]) for v, x in out]


def disjoint(out, annotated, kinds):
    """One vote per independent publisher for the same value. Keep conflicting evidence."""
    if not annotated:
        return
    slots = defaultdict(list)
    for eid, (origin, r) in out.items():
        slot = r["thing"], r["concept"]
        if slot in annotated:
            slots[slot].append((eid, origin["source"], typed.held(r["value"], kinds[r["concept"]])))
    for slot, rows in slots.items():
        links = annotated[slot] + [(s, None) for _, s, _ in rows]
        paths = provenance.ancestry(links, {})
        by_value = defaultdict(dict)
        for eid, source, value in rows:
            if source in paths:
                by_value[value][source] = paths[source]
        chosen = {value: set(provenance.independent(group)) for value, group in by_value.items()}
        for eid, source, value in sorted(rows):
            if source in chosen.get(value, ()):
                chosen[value].remove(source)
            else:
                del out[eid]


def draw(fields, means, kinds, many, ways=()):       # ways: the witnesses measured by their ways - the way of a claim is the name of its field. fields: (the name of the event, origin, thing, card, field, values) in the order they came -> {the name of a claim: (origin, record)}
    out = {}; has = set(); said = set()              # has: (thing, concept, witness) that took its one value; said: (thing, concept, witness, value) said already
    annotated = defaultdict(list)
    for fid, origin, thing, card, field, values in fields:
        # A bare publisher is the legacy format without upstream attribution.
        source = origin if isinstance(origin, str) else origin["source"]
        for concept, witness, stage in means.get((card, field), ()) + means.get((None, field), ()):
            kind = kinds.get(concept)
            if kind is None: continue                # the concept was taken back: the line says nothing
            if isinstance(origin, dict) and "derived_from" in origin:
                annotated[thing, concept].append((source, origin["derived_from"]))
            who = (thing, concept, witness)
            if concept not in many and who in has: continue
            for value, key, sd in takes(values, kind, concept in many):
                h = typed.held(value, kind)
                if h is None or who + (h,) in said or ("thing" in value and value["thing"] == thing): continue      # a thing is no value of its own bond
                said.add(who + (h,)); has.add(who)
                rec = {"type": "claim", "thing": thing, "concept": concept, "value": value, "key": key[:400], "said": sd[:400], "witness": witness, "stage": stage}
                if witness in ways: rec["way"] = field
                name = fid + MARK + concept + "~" + hashlib.blake2b(json.dumps(rec, ensure_ascii=False, sort_keys=True).encode("utf-8"), digest_size=6).hexdigest()
                out[name] = ({"source": source, "at": fid, "by": BY, "ver": VER}, rec)
    disjoint(out, annotated, kinds)
    return out
def selftest():
    K = {"born": "year", "place": "name", "people": "num", "work": "word"}; M = {(None, "birth"): (("born", "card", "s"), ("place", "card", "s")), (None, "job"): (("work", "card", "s"),), ("Town", "n"): (("people", "card", "s"),)}
    F = [("a/f/0", "src", "t:1", "Person", "birth", [{"said": "9 березня 1814", "date": "1814-03-09", "number": "9"}, {"said": "Моринці", "thing": "t:2"}, {"said": "Київщина", "thing": "t:3"}]),
         ("a/f/1", "src", "t:1", "Person", "job", [{"said": "поет", "thing": "t:4"}, {"said": "художник"}, {"said": "поет", "thing": "t:4"}]),
         ("a/f/2", "src", "t:1", "Person", "birth", [{"said": "1815", "date": "1815", "number": "1815"}]),      # a second card says another year: the witness has said its one
         ("a/f/3", "src", "t:1", "Person", "n", [{"said": "5", "number": "5"}]),                                # the line holds for the card Town only
         ("b/f/0", "src", "t:2", "Town", "n", [{"said": "3 500 осіб (2001)", "number": "3500"}]), ("b/f/1", "src", "t:2", "Town", "birth", [{"said": "t2", "thing": "t:2"}, {"said": "невідомо"}])]
    d = draw(F, M, K, {"work"}); got = sorted((r["thing"], r["concept"], next(iter(r["value"].values())), r["key"], o["at"]) for o, r in d.values())
    assert got == [("t:1", "born", "1814-03-09", "1814", "a/f/0"), ("t:1", "place", "t:2", "Моринці", "a/f/0"), ("t:1", "work", "t:4", "поет", "a/f/1"), ("t:1", "work", "художник", "художник", "a/f/1"), ("t:2", "people", "3500", "3500", "b/f/0")], got
    assert draw(F, M, K, {"work"}).keys() == d.keys() and all(typed.record(r) is None for o, r in d.values())      # the same cells and lines give the same names
    assert sorted(r["key"] for o, r in draw(F[1:2], {(None, "job"): (("work", "card", "s"),)}, {"work": "word"}, set()).values()) == ["поет"]      # a concept of one value takes the first
    assert [r["value"] for o, r in draw([("c/f/0", "s", "t:9", "C", "job", [{"said": "1900", "date": "1900", "number": "1900"}, {"said": "слюсар"}])], M, K, {"work"}).values()] == [{"text": "слюсар"}]
    assert draw(F, {(None, "birth"): (("gone", "card", "s"),)}, K, set()) == {}
    assert {r.get("way") for o, r in draw(F, M, K, {"work"}, {"card"}).values()} == {"birth", "job", "n"}
    print("bonds: the algorithm holds")
if __name__ == "__main__":
    if len(sys.argv) == 1: selftest(); sys.exit()
    if len(sys.argv) != 3 or not os.path.isdir(sys.argv[1]): sys.exit("usage: bonds.py STORE OUT.jsonl      the store is read, the events of the claims are written to OUT")
    import sqlite3, disk, mark
    d, out = sys.argv[1:3]; t0 = time.time()
    why = mark.apart(out, (), (d,))                  # the events are not written over a file of the store
    if why: sys.exit(why)
    W = sqlite3.connect(f"file:{disk.world(d)}?mode=ro", uri=True); kinds = dict(W.execute("select name, kind from concept")); many = {n for n, in W.execute("select name from concept where many")}; means = {}
    for body, in W.execute("select body from other where type = 'means' order by ev"):
        r = json.loads(body); means[(r.get("card"), r["field"])] = means.get((r.get("card"), r["field"]), ()) + ((r["concept"], r["witness"], r["stage"]),)
    def fields():
        for id, origin, body in W.execute("select event.id, event.origin, other.body from other join event on event.n = other.ev where other.type = 'field' order by other.ev"):
            r = json.loads(body)
            if (r["card"], r["field"]) in means or (None, r["field"]) in means: yield id, json.loads(origin), r["thing"], r["card"], r["field"], r["values"]
    ways = {n for n, b in W.execute("select name, body from witness") if json.loads(b).get("measure") == "ways"}
    want = draw(fields(), means, kinds, many, ways); print(f"  {len(want)} claims are said by the cells and the {sum(len(v) for v in means.values())} lines of meaning  [{time.time()-t0:.0f} s]", flush=True)
    live = {id: n for id, n in W.execute("select id, n from event where live and type = 'claim' and instr(id, ?) > 0", (MARK,))}; k = [0, 0]
    taken = lambda id: W.execute("select 1 from event where id = ?", (id,)).fetchone(); base = lambda id: re.sub(re.escape(AGAIN) + r"\d+$", "", id)      # the name of a claim without the number of its saying; the name of a field may hold any sign
    with open(out, "w", encoding="utf-8") as fo:
        for id, n in live.items():                   # said before, said no more
            if base(id) not in want:
                w = f"{id}/back"; i = 1
                while taken(w): i += 1; w = f"{id}/back{i}"
                fo.write(typed.event(w, "kb", op="withdraw", target=id, by=BY, ver=VER)); k[0] += 1
        have = {base(id) for id in live}
        for name, (origin, rec) in want.items():
            if name in have: continue
            id = name; i = 1
            while taken(id): i += 1; id = f"{name}{AGAIN}{i}"      # the name was said and taken back before: said again under a number
            fo.write(json.dumps({"id": id, "op": "assert", "origin": origin, "record": rec}, ensure_ascii=False) + "\n"); k[1] += 1
    print(f"{out}: {k[1]} claims to say, {k[0]} to take back, {len(want) - k[1]} stand as they are  [{time.time()-t0:.0f} s]")
