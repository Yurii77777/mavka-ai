# own.py - the facts of a talk: what a user said that no store holds, kept for that user alone.
#
# "Оля дала Ірі ключ. Іра поклала його в шухляду. Де ключ?" The key and the drawer are in no store. The talk keeps
# them itself, in the same typed events as the store of the world (kb/typed.py): things, names, referents, claims.
# This part knows no language: it takes events, and it answers what holds for a thing and a concept, and by which
# event. Who turns the words of a user into events is the reader of the teacher's side, and it is not here.
# The contract, in full: docs/own.md. In short:
#   a turn      a list of events, taken whole or not at all; the answer names the event that was refused, and why
#   the order   an assert takes the next place; a replace takes the place of its target (a correction of an early
#               saying stays early); a withdraw takes none
#   a concept   the teacher declares it (a record "concept"): "many" - several values at once; "changes" - one at
#               a time, a later one takes the place of an earlier one; neither - one value for ever
#   holds       many: the values whose last claim has the sign 1.  changes: the claims are walked in order, a
#               claim with the sign 1 sets the value now, a claim with the sign -1 on the value now empties it (an
#               older value does not come back).  for ever: one said value holds; several are a conflict, and
#               none of them is chosen
#   the bound   MOST events and BYTES bytes a talk; a turn over it is refused whole ("full"): nothing is forgotten
#               silently
# A talk is small, so nothing is indexed: what holds is read from the journal every time (2000 events at most).
#
# usage: python3 -I kb/own.py                        the self-test
#        python3 -I kb/own.py FILE [FILE ...]         notebooks of stories, a story a line (story() below reads one): every step against its expectation
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import typed
MOST = 2000; BYTES = 262144; OWN = "own:"; TAKES = ("thing", "names", "referent", "claim")
class Refused(Exception):
    def __init__(s, id, why): s.id = id; s.why = why
class Own:
    def __init__(s, concepts, known, most=MOST, size=BYTES):       # concepts: {name: (kind, many, changes)}, said by the teacher; known(name) - is it a thing of the shared store?
        s.concepts = concepts; s.known = known; s.most = most; s.size = size
        s.ev = {}; s.log = []; s.n = 0; s.b = 0     # ev: id -> an entry; log: the ids of the accepted events in their order; n: the last place given; b: the bytes of the journal
        # An entry: (the event as bytes of JSON, its digest, its place, live, the type of its record, its thing, its concept, the thing its value names).
        # The event is kept as text and its few names beside it: as objects of Python a talk took eight times the room (results/own.txt).
    def live(s, but=None): return [x for i, x in s.ev.items() if x[3] and i != but]                               # the live entries, all but one
    def thing(s, t, but=None): return any(x[4] == "thing" and x[5] == t for x in s.live(but))                     # is it a live thing of the talk?
    def named(s, t, but): return any(x[4] != "thing" and (x[5] == t or x[7] == t) for x in s.live(but))           # does a live event name the thing: a claim on it or with it as the value, its names, its referent?
    def fits(s, r, but=None):                         # a record against the talk as it is (without the event it replaces) -> what is wrong, or None
        t = r["type"]
        if t not in TAKES: return f"a record «{t}» is not said in a talk"
        if t == "thing": return "a thing of a talk is named «own:...»" if not r["thing"].startswith(OWN) else f"the thing «{r['thing']}» is there already" if s.thing(r["thing"], but) else None
        if not s.thing(r["thing"], but): return f"the talk has no thing «{r['thing']}»"
        if t != "claim": return None
        if "evidence" in r: return "a claim of a talk stands on what the user said, not on a passage of a text: no evidence"
        c = s.concepts.get(r["concept"])
        if c is None: return f"the concept «{r['concept']}» was not declared"
        if typed.held(r["value"], c[0]) is None: return f"the value is not of the kind «{c[0]}» of the concept «{r['concept']}»"
        v = r["value"].get("thing")
        if v is not None and not (s.thing(v, but) if v.startswith(OWN) else s.known(v)): return f"there is no thing «{v}», in the talk or in the store"
        return None
    def take(s, e):                                   # one event: kept, or Refused
        why = typed.check(e)
        if why: raise Refused(e.get("id") if isinstance(e, dict) else None, why)
        i = e["id"]; d = typed.digest(e); old = s.ev.get(i)
        if old:
            if old[1] == d: return                    # the same event again: a retry, nothing changes
            raise Refused(i, f"the id «{i}» is taken by another event")
        raw = json.dumps(e, ensure_ascii=False, separators=(",", ":")).encode("utf-8"); size = len(raw)
        if len(s.log) >= s.most or s.b + size > s.size: raise Refused("full", "full")
        new = e.get("record")
        if e["op"] == "assert":
            why = s.fits(new)
            if why: raise Refused(i, why)
            s.n += 1; place = s.n
        else:
            t = s.ev.get(e["target"])
            if not t or not t[3]: raise Refused(i, f"the target «{e['target']}» is not a live event of this talk")
            if new is not None:
                if new["type"] != t[4]: raise Refused(i, f"a record «{t[4]}» is replaced by a record «{t[4]}», not «{new['type']}»")
                why = s.fits(new, e["target"])
                if why: raise Refused(i, why)
            if t[4] == "thing" and (new is None or new["thing"] != t[5]) and s.named(t[5], e["target"]): raise Refused(i, f"the thing «{t[5]}» is named by a live event: take that back first")
            s.ev[e["target"]] = t[:3] + (False,) + t[4:]; place = t[2]
        r = new or {}; v = r.get("value")              # a withdraw is no saying: it is never live, and it is not taken back
        s.ev[i] = (raw, d, place, new is not None, r.get("type"), r.get("thing"), r.get("concept"), v.get("thing") if isinstance(v, dict) else None); s.log.append(i); s.b += size
    def keep(s): return (dict(s.ev), len(s.log), s.n, s.b)                                                      # the talk as it is now, to come back to
    def back(s, keep): s.ev, n, s.n, s.b = keep; s.ev = dict(s.ev); del s.log[n:]
    def event(s, i): return json.loads(s.ev[i][0])                                                                 # an accepted event, as it was said
    def tell(s, events):                              # a turn -> {"taken": True} | {"taken": False, "refused": the id of the event (or "full"), "why": ...}
        keep = s.keep()
        try:
            for e in events: s.take(e)
        except Refused as x: s.back(keep); return {"taken": False, "refused": x.id, "why": x.why}
        except BaseException: s.back(keep); raise     # a fault that is no refusal leaves nothing of the turn either
        return {"taken": True}
    def holds(s, thing, concept):                     # -> {"status": "known" | "unknown" | "conflict", "values": [{"value": V, "by": the id of the claim that supports it}]}
        c = s.concepts.get(concept); out = lambda st, L: {"status": st, "values": [{"value": r["value"], "by": i} for _, i, r in L]}
        if c is None: return out("unknown", [])
        kind, many, changes = c; same = lambda v: ("thing", v["thing"]) if "thing" in v else ("value", typed.held(v, kind))
        C = sorted(((x[2], i, json.loads(x[0])["record"]) for i, x in s.ev.items() if x[3] and x[4] == "claim" and x[5] == thing and x[6] == concept), key=lambda x: x[0])     # (place, id, record)
        if changes:
            now = None
            for x in C:
                if x[2].get("sign", 1) == 1: now = x
                elif now is not None and same(now[2]["value"]) == same(x[2]["value"]): now = None
            return out("known", [now]) if now else out("unknown", [])
        last = {}
        for x in C: last[same(x[2]["value"])] = x     # the last claim that says each value
        said = sorted((x for x in last.values() if x[2].get("sign", 1) == 1), key=lambda x: x[0])
        return out("unknown", []) if not said else out("known", said) if many or len(said) == 1 else out("conflict", said)
    def state(s): return {"v": 1, "events": [json.loads(s.ev[i][0]) for i in s.log]}                               # the whole talk as plain data
    def restore(s, st):                               # the journal is walked again: the same events in the same order leave the same talk
        if not isinstance(st, dict) or st.get("v") != 1 or not isinstance(st.get("events"), list): raise ValueError("not a state of the facts of a talk")
        was = (s.ev, s.log, s.n, s.b); s.ev = {}; s.log = []; s.n = 0; s.b = 0
        try:
            for e in st["events"]: s.take(e)
        except BaseException as x:
            s.ev, s.log, s.n, s.b = was              # a state that does not hold is refused, and the talk stays as it was
            if isinstance(x, Refused): raise ValueError(f"the state does not hold: the event «{x.id}»: {x.why}")
            raise
        return s
def concepts(path):                                  # a file of records "concept", a line a record -> what declared() gives. The concepts of a talk are declared so: they change by succession, and the store of the world takes no such concept
    with open(path, encoding="utf-8") as source:
        return declared(json.loads(l) for l in source if l.strip())
def declared(records):                               # the records "concept" of the teacher -> {name: (kind, many, changes)}
    out = {}
    for r in records:
        why = typed.record(r)
        if why or r["type"] != "concept": raise ValueError(why or "not a concept")
        if r["concept"] in out: raise ValueError(f"the concept «{r['concept']}» is declared twice")
        out[r["concept"]] = (r["kind"], bool(r.get("many")), bool(r.get("changes")))
    return out
def story(st):                             # a story (docs/own.md) -> [(the number of the step, what was expected, what came)] of the steps that failed
    C = declared(st.get("concepts", [])); store = set(st.get("store", [])); talks = {}; bad = []
    new = lambda: Own(C, store.__contains__, st.get("most", MOST))
    for k, step in enumerate(st["steps"]):
        u = step["user"]; T = talks.get(u) or talks.setdefault(u, new())
        if "tell" in step:
            r = T.tell(step["tell"]); want = {"taken": step["taken"], **({} if step["taken"] else {"refused": step["refused"]})}; got = {x: r[x] for x in r if x != "why"}
            if got != want: bad.append((k, want, r))
        elif "holds" in step:
            r = T.holds(*step["holds"])
            if r != step["is"]: bad.append((k, step["is"], r))
        elif step.get("save"): talks[u] = new().restore(json.loads(json.dumps(T.state())))
        elif step.get("forget"): talks.pop(u, None)
        else: bad.append((k, "a step of a story", step))
    return bad
def selftest():
    C = declared([{"type": "concept", "concept": "місце", "kind": "name", "changes": True}, {"type": "concept", "concept": "має", "kind": "name", "many": True}, {"type": "concept", "concept": "рік", "kind": "year"}])
    o = {"source": "talk"}; T = Own(C, {"w:1"}.__contains__, most=12)
    ev = lambda i, r, op="assert", target=None: {"id": i, "op": op, "origin": o, **({"target": target} if target else {}), **({"record": r} if r else {})}
    th = lambda t: {"type": "thing", "thing": t, "title": t}; cl = lambda t, c, v, sign=1: {"type": "claim", "thing": t, "concept": c, "value": v, "key": "k", "witness": "user", "stage": "talk", "sign": sign}
    V = lambda r: (r["status"], [(x["value"], x["by"]) for x in r["values"]])
    assert T.tell([ev("k", th("own:key")), ev("d", th("own:drawer")), ev("b", th("own:bag")), ev("1", cl("own:key", "місце", {"thing": "own:drawer"}))]) == {"taken": True}
    assert V(T.holds("own:key", "місце")) == ("known", [({"thing": "own:drawer"}, "1")]) and T.holds("own:key", "вік")["status"] == "unknown" and T.holds("own:x", "місце")["status"] == "unknown"
    assert T.tell([ev("2", cl("own:key", "місце", {"thing": "own:bag"}))])["taken"] and V(T.holds("own:key", "місце"))[1][0][1] == "2"                  # a later place takes the place of an earlier one
    assert T.tell([ev("3", cl("own:key", "місце", {"thing": "w:1"}), "replace", "1")])["taken"] and V(T.holds("own:key", "місце"))[1][0][1] == "2"     # a correction of the early saying stays early
    assert T.tell([ev("4", cl("own:key", "місце", {"thing": "own:bag"}, -1))])["taken"] and V(T.holds("own:key", "місце")) == ("unknown", [])           # denied: the older place does not come back
    r = T.tell([ev("5", cl("own:key", "місце", {"thing": "own:drawer"})), ev("6", cl("own:key", "місце", {"thing": "own:nowhere"}))]); assert r["taken"] is False and r["refused"] == "6" and "5" not in T.ev and len(T.log) == 7   # a turn is taken whole or not at all
    assert T.tell([ev("2", cl("own:key", "місце", {"thing": "own:bag"}))])["taken"] and len(T.log) == 7 and T.tell([ev("2", cl("own:key", "місце", {"thing": "w:1"}))])["refused"] == "2"                # a retry; a taken id
    assert T.tell([ev("8", cl("own:key", "рік", {"date": "1990-05"})), ev("9", cl("own:key", "рік", {"text": "1990"})), ev("10", cl("own:key", "рік", {"date": "1991"}))])["taken"] and V(T.holds("own:key", "рік"))[0] == "conflict"
    assert [b for _, b in V(T.holds("own:key", "рік"))[1]] == ["9", "10"] and T.tell([ev("11", None, "withdraw", "10")])["taken"] and V(T.holds("own:key", "рік")) == ("known", [({"text": "1990"}, "9")])
    assert T.tell([ev("12", cl("own:key", "має", {"text": "x"})), ev("13", cl("own:key", "має", {"text": "y"}))]) == {"taken": False, "refused": "full", "why": "full"} and len(T.log) == 11
    assert T.tell([ev("x", th("own:key"))])["refused"] == "x" and T.tell([ev("x", th("w:9"))])["refused"] == "x" and T.tell([ev("x", {"type": "names", "thing": "w:1", "names": {"a": 1}})])["refused"] == "x"
    assert T.tell([ev("x", None, "withdraw", "k")])["refused"] == "x" and T.tell([ev("x", th("own:k2"), "replace", "k")])["refused"] == "x" and T.tell([ev("x", {"type": "concept", "concept": "c", "kind": "name"})])["refused"] == "x"
    assert T.tell([ev("x", cl("own:key", "рік", {"thing": "own:bag"}))])["refused"] == "x" and T.tell([ev("x", None, "withdraw", "11")])["refused"] == "x" and T.tell([ev("x", None, "withdraw", "1")])["refused"] == "x"
    R = Own(C, {"w:1"}.__contains__, most=12).restore(json.loads(json.dumps(T.state()))); assert all(R.holds("own:key", c) == T.holds("own:key", c) for c in C) and R.n == T.n and R.b == T.b and list(R.ev) == list(T.ev)
    def torn(): yield ev("z", th("own:z")); raise KeyError("torn")
    for bad in (lambda: T.tell(torn()), lambda: T.restore({"v": 1, "events": [ev("z", th("own:z")), ev("y", th("w:9"))]})):      # a turn that breaks in the middle, a state that does not hold: the talk stays as it was
        try: bad(); assert False
        except (KeyError, ValueError): assert "z" not in T.ev and len(T.log) == 11 and R.b == T.b and list(R.ev) == list(T.ev)
    S = {"story": "s", "store": [], "concepts": [{"type": "concept", "concept": "місце", "kind": "name", "changes": True}], "steps": [{"user": "a", "tell": [ev("k", th("own:key")), ev("1", cl("own:key", "місце", {"text": "Стіл"}))], "taken": True},
         {"user": "b", "holds": ["own:key", "місце"], "is": {"status": "unknown", "values": []}}, {"user": "a", "save": True}, {"user": "a", "holds": ["own:key", "місце"], "is": {"status": "known", "values": [{"value": {"text": "Стіл"}, "by": "1"}]}},
         {"user": "a", "forget": True}, {"user": "a", "holds": ["own:key", "місце"], "is": {"status": "unknown", "values": []}}, {"user": "a", "tell": [ev("k", th("own:кіт"))], "taken": True}]}
    assert story(S) == [] and len(story({**S, "steps": S["steps"][:1] + [{"user": "a", "holds": ["own:key", "місце"], "is": {"status": "unknown", "values": []}}]})) == 1
    print("own: the facts of a talk hold")
if __name__ == "__main__":
    if len(sys.argv) < 2: selftest(); sys.exit()
    fail = 0; none = [f for f in sys.argv[1:] if not os.path.isfile(f)]
    if none: sys.exit(f"usage: own.py [FILE ...]\n  no file {none[0]}")
    read = {f: [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()] for f in sys.argv[1:]}      # every notebook is read before a story is told
    none = [f for f in read if not read[f] or not all(isinstance(st, dict) and st.get("steps") for st in read[f])]
    if none: sys.exit(f"{none[0]}: no story, or a story of no step: nothing is measured")
    for f, S in read.items():
        n = sum(len(st["steps"]) for st in S); wrong = 0; broke = 0
        for st in S:
            bad = story(st); wrong += len(bad); broke += bool(bad)
            for k, want, got in bad[:2]: print(f"  {st['story']}, step {k}:\n    expected {json.dumps(want, ensure_ascii=False)[:300]}\n    came     {json.dumps(got, ensure_ascii=False)[:300]}")
        print(f"{f}: {len(S)} stories, {n} steps; stories that differ {broke}, steps that differ {wrong}"); fail += wrong
    sys.exit(1 if fail else 0)
