# talk.py - what a user said, read by the teacher's reader, becomes facts of the talk; a question is answered from them.
#
# The reader (lang/uk/utter.py) knows the language and gives a reading without one: a concept, a mention of the thing
# it is said of, a value. This part knows no word. It finds which thing of the talk a mention means, keeps the fact
# as typed events (kb/own.py), and answers a question by what holds there.
#
# A mention is one of:
#   speaker   the one who speaks: one thing a talk
#   noun      a thing named by a word: the thing of the talk that has this name and all the marks the mention gives
#             ("ключ від гаража"); none - a new thing (in a statement); several - the model asks which
#   pronoun   a thing pointed at: the things that agree with it in gender and number, the one spoken of last
#   place     a place pointed at ("там"): the place spoken of last
#   omitted   the thing is left out: the thing the turn before spoke of
# A thing spoken of in a sentence that was not read is marked: what the talk holds of it may be old, and an answer
# about it is given as not sure ("sure": false) until a new fact of it is kept.
# A sentence is kept whole or not at all, and the model says which sentences of a turn it did not read: nothing is
# kept silently (docs/talk.md). When a mention of a read sentence has no thing, or two fit, nothing of the turn is
# kept. The things an unread sentence speaks of are in the talk all the same, with no fact about them: "Оля дала Ірі ключ. Іра поклала його в шухляду." - the first sentence says nothing of a place, and
# "його" still means its key.
#
# Said plainly: which thing a pronoun means is decided by a rule here (it agrees, and it was spoken of last), not
# learned yet. The measure of it: results/reader.txt.
import sys, os, json, math, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from working import Question
ME = "own:me"; TAU = 0.5; SURE = 0.9                 # a reading is kept when it is likelier right than wrong; an answer is said as sure when the fact it stands on is at least SURE
class Talk:
    def __init__(s, own, me=ME, w=None):              # me: how the speaker is called in a state (the word of the reader of the language; with none, the id); w: the fitted weights of the marks {"b": .., "w": {mark: ..}}
        s.question = None; s.unheard = []
        s.own = own; s.me = me; s.w = w; s.things = {}; s.k = 0; s.n = 0; s.t = 0; s.e = 0; s.last = None; s.focus = None
        # things: id -> {"label", "names", "mods", "agree", "mine", "place": was it a place, "seen": when it was spoken of last}
    def suits(s, M, T):                              # may the pronoun mean the thing? what is not known does not forbid
        a, b = M.get("agree") or {}, T["agree"] or {}
        return all(not a.get(k) or not b.get(k) or set(a[k]) & set(b[k]) for k in ("gender", "number"))
    def bind(s, M, taken=()):                        # a mention -> ("one", id) | ("new", None) | ("many", [ids]) | ("none", None)
        how = M["how"]; live = [(a, T) for a, T in s.things.items() if a not in taken]
        if how == "speaker": return ("one", ME)
        if how == "noun":
            C = [a for a, T in live if a != ME and set(M["names"]) & set(T["names"]) and set(M["mods"]) <= set(T["mods"])]
            C = [a for a in C if s.things[a]["mine"]] or C if M["mine"] else C          # "моя корона" is the speaker's crown when there is one; else the crown of the talk
            E = [a for a in C if set(s.things[a]["mods"]) == set(M["mods"])] or C
            return ("one", E[0]) if len(E) == 1 else ("many", E) if E else ("new", None)
        if how == "omitted": return ("one", s.focus) if s.focus in s.things and s.focus not in taken else ("none", None)
        C = sorted((a for a, T in live if a != ME and (T["place"] if how == "place" else s.suits(M, T))), key=lambda a: -s.things[a]["seen"])
        return ("one", C[0]) if C else ("none", None)
    def see(s, a): s.k += 1; s.things[a]["seen"] = s.k
    def event(s, record): s.e += 1; return {"id": f"e{s.e}", "op": "assert", "origin": {"source": "talk", "at": str(s.t)}, "record": record}
    def make(s, M, E):                               # a new thing of the talk for a mention; its event goes to E
        s.n += 1; a = ME if M["how"] == "speaker" else f"own:{s.n}"; label = s.me if a == ME else M["label"]
        s.things[a] = {"label": label, "names": list(M.get("names", [])), "mods": list(M.get("mods", [])), "agree": M.get("agree") or {}, "mine": bool(M.get("mine")), "place": False, "seen": 0, "unread": False}
        E.append(s.event({"type": "thing", "thing": a, "title": label, "label": label})); return a      # whose the thing is stands in "mine", with no word: the order of the words of a title is the language's, not made here
    def thing(s, M, E, taken=(), new=True, said=""): # the thing a mention means -> (id, None) | (None, why)
        how, x = s.bind(M, taken)
        if how == "many": return None, {"did": "ask back", "of": [s.things[a]["label"] for a in x], "ids": x}
        a = (x if x in s.things else s.make(M, E) if x == ME else None) if how == "one" else s.make(M, E) if how == "new" and new else None
        if a is None: return None, {"did": "unknown", "new": True, "proper": bool(M.get("proper") and not M.get("mine"))} if how == "new" else {"did": "lost", "why": "a thing is pointed at and none is there"}     # "new": the talk never spoke of such a thing
        c = M.get("called")                          # "мій пес Грім": the mention says how the thing is called, too
        if c and c["text"].lower() not in s.things[a]["names"]:
            s.things[a]["names"].append(c["text"].lower()); E.append(s.event({"type": "claim", "thing": a, "concept": c["concept"], "value": {"text": c["text"]}, "key": c["text"], "witness": "user", "stage": "talk", "said": said}))
        return a, None
    def prob(s, A):                                  # how likely the reading says a fact that holds: a logistic regression over its marks (fitted by a tool kept outside the project)
        if "marks" not in A: return 1.0             # a reading with no marks is typed by a hand that knows (a test, a tool): it is taken
        if s.w is None: return 0.0                   # a reading of a reader, and nothing was fitted to judge it by: it is not believed. Typed events are still taken (Own.tell)
        return 1.0 / (1.0 + math.exp(-(s.w["b"] + sum(s.w["w"].get(m, 0.0) for m in set(A["marks"])))))
    def rank(s, A):                                  # how well the mentions of a reading find things of the talk: 0 - all are there; 100 and more - a mention points at a thing and none is there
        return sum({"one": 0, "new": 1, "many": 2}.get(s.bind(m)[0], 100) for m in [A["subject"]] + ([A["value"]["thing"]] if "thing" in (A.get("value") or {}) else []))
    def choose(s, c):                                # the reading of a sentence that is taken -> (the reading, how likely it is), or None: the sentence is not read
        ask = [A for A in c["alts"] if A["act"] == "ask"]
        # A plausible relation does not establish the scope of a negation.
        tell = [A for A in c["alts"] if A["act"] != "ask" and
                ("deny" not in A.get("marks", ()) or A.get("sign") == -1)]
        if ask: return min(ask, key=s.rank), 1.0     # of the ways to ask, the one whose thing is in the talk
        best = max(((s.prob(A), -s.rank(A), -i, A) for i, A in enumerate(tell)), key=lambda x: x[:3], default=None)
        return (best[3], best[0]) if best and best[0] >= TAU and best[1] > -100 else None
    def unread(s, c):                                # a sentence that was not read keeps no fact. The things it speaks of are in the talk all the same, to be pointed at;
        E = []                                       # and what the talk holds of them, and of the thing spoken of last, may be old now
        if s.focus in s.things: s.things[s.focus]["unread"] = True
        for M in c.get("spoken", []):
            how, x = s.bind(M)
            for a in ([x] if how == "one" and x in s.things else [s.make(M, E)] if how in ("new", "one") else x):
                s.see(a) if how != "many" else None; s.things[a]["unread"] = True
                if how != "many" and a != ME and M.get("obj"): s.focus = a         # the thing something was done to is the one a sentence after it leaves out
        if E and not s.own.tell(E)["taken"]: [s.things.pop(e["record"]["thing"], None) for e in E if e["record"]["type"] == "thing"]
    def lookup(s, sub, concept):
        h = s.own.holds(sub, concept); s.see(sub); s.focus = sub; s.last = concept
        if h["status"] == "unknown": return {"did": "unknown"}
        V = [s.value(v) for v in h["values"]]
        return {"did": "answer", "concept": concept, "conflict": h["status"] == "conflict", "sure": not s.things[sub]["unread"] and h["status"] != "conflict" and all(v["p"] >= SURE for v in V), "of": s.things[sub]["label"], "values": V}
    def describe(s, key):
        thing = s.things.get(key, {})
        return set(thing.get("names", ())) | set(thing.get("mods", ()))
    def resume(s, hint):
        question = s.question.refine(hint, s.describe)
        s.question = question
        if question is None:
            return None
        s.t += 1
        if not question.resolved:
            return {"did": "ask back", "of": [s.things[a]["label"] for a in question.live]}
        _, concept, sub = question.fill(question.live[0])
        result = s.lookup(sub, concept)
        if question.used.intersection(s.things[sub]["names"]):
            for other in s.own.concepts:
                h = s.own.holds(sub, other)
                if any(v["value"].get("text", "").lower() in question.used for v in h["values"]):
                    result.setdefault("refs", []).extend(v["by"] for v in h["values"])
                    if h["status"] == "conflict":
                        result.update(sure=False, conflict=True)
        return result
    def one(s, c, A, p=1.0, *, single=True):         # a sentence and its reading -> what it did
        E = []; concept = A["concept"] or s.last; keep = s.mark()
        if concept is None and A["act"] != "note": return {"did": "lost", "why": "a question of nothing asked before"}
        sub, why = s.thing(A["subject"], E, new=A["act"] != "ask", said=c["said"])
        if A["act"] == "ask":
            if why and why["did"] == "ask back":     # several things fit: when they all hold the same, there is nothing to ask
                H = [json.dumps([v["value"] for v in s.own.holds(a, concept)["values"]], sort_keys=True) for a in why["ids"]]
                if len(set(H)) == 1: sub, why = why["ids"][0], None
                elif single:
                    s.question = Question.open(("ask", concept, None), why["ids"])
            if why: s.back(keep); s.last = concept if why["did"] != "lost" else s.last; return {k: v for k, v in why.items() if k != "ids"}
            if E and not s.own.tell(E)["taken"]: s.back(keep); return {"did": "lost", "why": "the talk is full"}
            return s.lookup(sub, concept)
        if why: s.back(keep); return {k: v for k, v in why.items() if k != "ids"}
        if A["act"] == "note":                       # the thing was spoken of, and nothing of the kept kinds was said of it but, maybe, how it is called
            if E and not s.own.tell(E)["taken"]: s.back(keep); return {"did": "lost", "why": "the talk is full"}
            s.see(sub); s.focus = sub; return {"did": "noted"}
        V = A["value"]; way = A.get("way")
        sign = A.get("sign", 1)
        if "thing" in V:
            val, why = s.thing(V["thing"], E, taken=(sub,), said=c["said"])
            if why: s.back(keep); return {k: v for k, v in why.items() if k != "ids"}
            s.things[val]["place"] = True; s.see(val); V = {"thing": val}; key = s.things[val]["label"]
        else:
            key = V.get("text") or V.get("number")
            if sign > 0 and "text" in V and V["text"].lower() not in s.things[sub]["names"]:
                s.things[sub]["names"].append(V["text"].lower())
        E.append(s.event({"type": "claim", "thing": sub, "concept": concept, "value": V,
                          "key": key, "witness": "user", "stage": "talk", "said": c["said"],
                          "p": max(0.001, round(p, 3)), **({"sign": sign} if sign < 0 else {}),
                          **({"way": way} if way else {})}))
        r = s.own.tell(E)
        if not r["taken"]: s.back(keep); return {"did": "lost", "why": r["why"]}
        s.see(sub); s.focus = sub; s.things[sub]["unread"] = False; return {"did": "told"}
    def mark(s): return (s.own.keep(), json.dumps([s.things, s.k, s.n, s.last, s.focus, s.e]))                  # the talk as it is now, to come back to
    def back(s, keep): s.own.back(keep[0]); s.things, s.k, s.n, s.last, s.focus, s.e = json.loads(keep[1])
    def hear(s, clauses, keep=None):                            # the readings of a turn -> {"did": "told" | "noted" | "answer" | "unknown" | "ask back" | "lost", "told": how many facts were kept, "unread": how many sentences were not read}
        s.question = None; s.unheard = []
        if not clauses: return {"did": "lost", "why": "nothing was said"}
        t0 = s.t; s.t += 1; keep = keep or s.mark(); out = None; told = 0; unread = 0
        try:
            for c in clauses:
                got = s.choose(c) if c["alts"] else None
                if got is None and c.get("joint"):
                    s.back(keep)
                    return {"did": "lost", "why": "incomplete assertion", "told": 0, "unread": 1}
                if got is None: s.unread(c); s.unheard.append(c["said"]); unread += 1; continue
                r = s.one(c, *got, single=len(clauses) == 1)
                if r["did"] in ("lost", "ask back") and got[0]["act"] != "ask": s.back(keep); return r        # a mention has no thing, or two fit: nothing of the turn is kept; the turn was one turn all the same
                told += r["did"] == "told"
                if out is None or r["did"] not in ("told", "noted") or out["did"] in ("told", "noted"): out = r
        except BaseException: s.back(keep); s.t = t0; raise      # a turn that breaks in the middle leaves the talk as it was before it, as a turn of typed events does (kb/own.py, tell).
        # All or nothing covers these two: a turn that raises, and a turn with a read statement whose mention has no thing or two. A sentence that is only not read takes nothing back: the sentences read before it stay kept, and "unread" says how many were not
        out = dict(out or {"did": "lost", "why": "a sentence was not read"}, told=told)
        if unread: out["unread"] = unread             # said aloud: so many sentences of the turn were not read
        if out["did"] == "noted" and told: out["did"] = "told"
        return out
    def value(s, v):                                 # a value that holds -> {"label": how it is called, "way": how the thing stands to it}
        x = v["value"]; r = s.own.event(v["by"])["record"]
        return {"label": s.things[x["thing"]]["label"] if "thing" in x and x["thing"] in s.things else x.get("thing") or x.get("text") or x.get("number"), "way": r.get("way"), "by": v["by"], "p": r.get("p", 1.0)}
    def holds(s):                                    # all that holds in the talk -> [[the thing, the concept, the value]], as they are called
        out = []
        for a, T in s.things.items():
            for c in s.own.concepts:
                for v in s.own.holds(a, c)["values"]: out.append([T["label"], c, s.value(v)["label"]])
        return out
    def state(s):                                    # plain data of its own: the one who holds a state cannot change the talk through it, nor the talk the state
        state = {"v": 1, "things": copy.deepcopy(s.things), "k": s.k, "n": s.n, "t": s.t, "e": s.e, "last": s.last, "focus": s.focus}
        if s.question and s.question.goal[0] == "ask":
            state["choice"] = dict(pool=list(s.question.pool), live=list(s.question.live), used=sorted(s.question.used))
        return state
    def restore(s, st):
        if not isinstance(st, dict) or st.get("v") != 1: raise ValueError("not a state of a talk read")
        question = None
        if "choice" in st:
            # Rebuild a read-only lookup from this talk's own events. No
            # supplied frame, command, public id or proof is accepted.
            data = st["choice"]
            if (type(data) is not dict or data.keys() != {"pool", "live", "used"}
                    or not all(type(row) is list and all(type(x) is str for x in row)
                               and len(row) == len(set(row)) for row in data.values())):
                raise ValueError("invalid choice state")
            pool, live, used = data["pool"], data["live"], data["used"]
            if (len(pool) < 2 or not live or not set(live) <= set(pool)
                    or type(st.get("last")) is not str or st["last"] not in s.own.concepts
                    or not all(k in st["things"] and s.own.thing(k) for k in pool)
                    or not set(used) <= {w for k in pool for w in st["things"][k]["names"] + st["things"][k]["mods"]}):
                raise ValueError("invalid choices for this talk")
            question = Question(("ask", st["last"], None), tuple(pool), tuple(live), frozenset(used))
        s.question = question
        s.things = copy.deepcopy(st["things"]); s.k, s.n, s.t, s.e, s.last, s.focus = st["k"], st["n"], st["t"], st["e"], st["last"], st["focus"]; return s
def selftest():
    import own
    C = own.declared([{"type": "concept", "concept": "місце", "kind": "name", "changes": True}, {"type": "concept", "concept": "ім'я", "kind": "name"}, {"type": "concept", "concept": "вік", "kind": "num", "changes": True}])
    N = lambda w, g="m", **k: {"how": "noun", "names": [w], "mods": [], "label": w, "agree": {"gender": [g], "number": ["sg"]}, "mine": False, **k}; P = lambda g: {"how": "pronoun", "agree": {"gender": [g], "number": ["sg"]}}
    tell = lambda sub, c, v, way=None: [{"said": "-", "alts": [{"act": "tell", "concept": c, "subject": sub, "value": v, **({"way": way} if way else {})}]}]; ask = lambda sub, c: [{"said": "-", "alts": [{"act": "ask", "concept": c, "subject": sub}]}]
    T = Talk(own.Own(C, lambda x: False), me="я"); L = lambda r: [v["label"] for v in r["values"]]
    assert T.hear(tell(N("ключ"), "місце", {"thing": N("шухляда", "f")}, "у"))["did"] == "told" and L(T.hear(ask(P("m"), "місце"))) == ["шухляда"] and T.hear(ask(P("f"), "місце"))["did"] == "unknown"
    assert T.hear(tell(P("m"), "місце", {"thing": N("сумка", "f")}, "в"))["did"] == "told" and T.holds() == [["ключ", "місце", "сумка"]] and T.hear(ask(N("телефон"), "місце"))["did"] == "unknown" and len(T.things) == 3
    assert T.hear(tell({"how": "speaker"}, "вік", {"number": "30"}))["did"] == "told" and T.hear(ask({"how": "speaker"}, "вік"))["values"][0]["label"] == "30" and ["я", "вік", "30"] in T.holds()
    a = N("ключ", mods=["від гараж"], label="ключ від гаража"); b = N("ключ", mods=["від дім"], label="ключ від дому"); U = Talk(own.Own(C, lambda x: False))
    assert U.hear(tell(a, "місце", {"thing": N("шафа", "f")}, "у"))["told"] == 1 and U.hear(tell(b, "місце", {"thing": N("стіл")}, "на"))["told"] == 1 and U.hear(ask(N("ключ"), "місце")) == {"did": "ask back", "of": ["ключ від гаража", "ключ від дому"], "told": 0}
    t = U.t; assert L(U.hear(ask(b, "місце"))) == ["стіл"] and U.hear(tell(N("ключ"), "місце", {"thing": N("стіл")}, "на"))["did"] == "ask back" and len(U.own.log) == 6 and U.t == t + 2      # a turn that asks back keeps nothing, and is one turn: two turns, the count is two more
    assert U.hear(tell(N("корона", "f", mine=True), "місце", {"thing": N("стіл")}, "на"))["told"] == 1 and [r["title"] for r in (U.own.event(i)["record"] for i in U.own.log) if r.get("label") == "корона"] == ["корона"] and [T_["mine"] for T_ in U.things.values() if T_["label"] == "корона"] == [True]      # a thing of the speaker: the title is its label, no word is put before it
    W = Talk(own.Own(C, lambda x: False), w={"b": 0.0, "w": {"good": 3.0, "bad": -3.0}}); g = tell(N("ключ"), "місце", {"thing": N("шафа", "f")}, "у"); g[0]["alts"][0]["marks"] = ["good"]; b = tell(N("ключ"), "місце", {"thing": N("стіл")}, "на"); b[0]["alts"][0]["marks"] = ["bad"]
    assert W.hear(b) == {"did": "lost", "why": "a sentence was not read", "told": 0, "unread": 1} and W.hear(g)["told"] == 1 and W.hear([{"said": "-", "alts": b[0]["alts"] + g[0]["alts"]}])["told"] == 1 and W.holds() == [["ключ", "місце", "шафа"]]     # the likelier reading is kept; an unlikely one is not read
    r = W.hear(ask(N("ключ"), "місце")); assert r["sure"] is True and r["values"][0]["p"] > 0.95 and W.hear(tell({**N("пес"), "called": {"concept": "ім'я", "text": "Грім"}}, "місце", {"thing": N("диван")}, "на"))["told"] == 1 and ["пес", "ім'я", "Грім"] in W.holds() and L(W.hear(ask(N("грім"), "місце"))) == ["диван"]
    k = len(T.own.log); assert T.hear(tell(N("ключ"), "місце", {"thing": N("полиця", "f")}, "на") + [{"said": "?", "alts": []}]) == {"did": "told", "told": 1, "unread": 1} and len(T.own.log) == k + 2 and T.hear([])["did"] == "lost"      # a sentence that was not read is said aloud
    r = T.hear(ask(N("ключ"), "місце")); assert L(r) == ["полиця"] and r["sure"] is False and T.hear([{"said": "?", "alts": []}]) == {"did": "lost", "why": "a sentence was not read", "told": 0, "unread": 1}; k = len(T.own.log)                              # and what is held of the thing spoken of last may be old
    assert T.hear(tell(N("книжка", "f"), "місце", {"thing": N("полиця", "f")}, "на") + tell({"how": "pronoun", "agree": {"number": ["pl"]}}, "місце", {"thing": {"how": "place"}}, "туди")) == {"did": "told", "told": 1, "unread": 1} and "книжка" in [x["label"] for x in T.things.values()]      # a sentence that points at nothing is not read; the one before it is kept
    R = Talk(own.Own(C, lambda x: False), me="я"); R.own.restore(json.loads(json.dumps(T.own.state()))); R.restore(json.loads(json.dumps(T.state()))); assert R.holds() == T.holds() and L(R.hear(ask(P("m"), "місце"))) == ["полиця"]
    Z = Talk(own.Own(C, lambda x: False)); z = tell(N("ключ"), "місце", {"thing": N("шафа", "f")}, "у"); z[0]["alts"][0]["marks"] = ["good"]; assert Z.hear(z)["told"] == 0 and Z.holds() == []      # a reader's reading with no fitted weights is not believed
    X = Talk(own.Own(C, lambda x: False)); X.hear(tell(N("ключ"), "місце", {"thing": N("шафа", "f")}, "у")); was = (json.dumps(X.state()), len(X.own.log), X.holds())
    try: X.hear(tell(N("книжка", "f"), "місце", {"thing": N("полиця", "f")}, "на") + [{"said": "-", "alts": [{"act": "tell", "concept": "місце"}]}]); assert False      # the second sentence is broken: reading it raises
    except KeyError: assert (json.dumps(X.state()), len(X.own.log), X.holds()) == was                                                       # and the first sentence of that turn is not kept: a turn that breaks is not kept in part
    st = X.state(); st["things"]["own:1"]["names"].append("x"); st["things"].pop("own:2"); assert json.dumps(X.state()) == was[0]            # a state handed out is not the talk itself
    st = X.state(); Y = Talk(own.Own(C, lambda x: False)).restore(st); st["things"]["own:1"]["names"].append("x"); assert Y.things == X.things and Y.things is not X.things
    print("talk: the facts are kept and answered")
if __name__ == "__main__": selftest()
