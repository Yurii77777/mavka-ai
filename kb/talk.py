# talk.py - what a user said, read by the teacher's reader, becomes facts of the talk; a question is answered from them.
#
# The reader (teacher/utter.py) knows the language and gives a reading without one: a concept, a mention of the thing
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
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ME = "own:me"
class Talk:
    def __init__(s, own, me="я"):                    # me: how the speaker is called in a state (the teacher's word)
        s.own = own; s.me = me; s.things = {}; s.k = 0; s.n = 0; s.t = 0; s.last = None; s.focus = None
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
    def make(s, M, E, at):                           # a new thing of the talk for a mention; its event goes to E
        s.n += 1; a = ME if M["how"] == "speaker" else f"own:{s.n}"; label = s.me if a == ME else M["label"]
        s.things[a] = {"label": label, "names": list(M.get("names", [])), "mods": list(M.get("mods", [])), "agree": M.get("agree") or {}, "mine": bool(M.get("mine")), "place": False, "seen": 0, "unread": False}
        E.append({"id": f"t{at}.{len(E)}", "op": "assert", "origin": {"source": "talk", "at": str(at)}, "record": {"type": "thing", "thing": a, "title": ("my " if M.get("mine") else "") + label, "label": label}}); return a
    def thing(s, M, E, at, taken=(), new=True):      # the thing a mention means -> (id, None) | (None, why)
        how, x = s.bind(M, taken)
        if how == "one": return (x if x in s.things else s.make(M, E, at) if x == ME else None), None
        if how == "many": return None, {"did": "ask back", "of": [s.things[a]["label"] for a in x], "ids": x}
        if how == "new" and new: return s.make(M, E, at), None
        return None, {"did": "unknown"} if how == "new" else {"did": "lost", "why": "a thing is pointed at and none is there"}
    def hear(s, clauses):                            # the readings of a turn -> {"did": "told" | "answer" | "unknown" | "ask back" | "lost", ...}
        if not clauses: return {"did": "lost", "why": "nothing was said"}
        s.t += 1; keep = (s.own.keep(), json.dumps([s.things, s.k, s.n, s.last, s.focus])); out = {"did": "lost", "why": "a sentence was not read"} if any(not c["alts"] for c in clauses) else {"did": "told", "told": 0}; unread = 0
        def undo(r): s.own.back(keep[0]); s.things, s.k, s.n, s.last, s.focus = json.loads(keep[1]); return r
        for c in clauses:
            if not c["alts"]:                        # a sentence that was not read keeps no fact. The things it speaks of are in the talk all the same, to be pointed at;
                E = []; unread += 1                  # and what the talk holds of them, and of the thing spoken of last, may be old now
                if s.focus in s.things: s.things[s.focus]["unread"] = True
                for M in c.get("spoken", []):
                    how, x = s.bind(M)
                    for a in ([x] if how == "one" else [s.make(M, E, s.t)] if how == "new" else x):
                        s.see(a) if how != "many" else None; s.things[a]["unread"] = True
                if E and not s.own.tell(E)["taken"]: [s.things.pop(e["record"]["thing"]) for e in E]
                continue
            best = None
            for A in c["alts"]:                      # the reading whose mentions find things of the talk comes before one that needs new things
                rank = sum({"one": 0, "new": 1}.get(s.bind(m)[0], 2) for m in [A["subject"]] + ([A["value"]["thing"]] if "thing" in (A.get("value") or {}) else []))
                if best is None or rank < best[0]: best = (rank, A)
            A = best[1]; E = []; concept = A["concept"] or s.last
            if concept is None: return undo({"did": "lost", "why": "a question of nothing asked before"})
            sub, why = s.thing(A["subject"], E, s.t, new=A["act"] == "tell")
            if A["act"] == "ask":
                if why and why["did"] == "ask back":                           # several things fit: when they all hold the same, there is nothing to ask
                    H = [s.own.holds(a, concept) for a in why["ids"]]
                    if all(json.dumps(h["values"] and [v["value"] for v in h["values"]], sort_keys=True) == json.dumps(H[0]["values"] and [v["value"] for v in H[0]["values"]], sort_keys=True) for h in H): sub, why = why["ids"][0], None
                if why:
                    if why["did"] == "lost": return undo(why)
                    out = {k: v for k, v in why.items() if k != "ids"}; s.last = concept; continue
                told = out.get("told", 0)
                if E and s.own.tell(E)["taken"] is False: return undo({"did": "lost", "why": "the talk is full"})
                h = s.own.holds(sub, concept); s.see(sub); s.focus = sub; s.last = concept
                out = {"did": "unknown", "told": told} if h["status"] == "unknown" else {"did": "answer", "concept": concept, "conflict": h["status"] == "conflict", "sure": not s.things[sub]["unread"] and h["status"] != "conflict", "told": told, "of": s.things[sub]["label"], "values": [s.value(v) for v in h["values"]]}
                continue
            if why: return undo({k: v for k, v in why.items() if k != "ids"})
            if A["act"] == "note":                   # the thing was spoken of and nothing of the kept kinds was said of it
                if E and not s.own.tell(E)["taken"]: return undo({"did": "lost", "why": "the talk is full"})
                s.see(sub); s.focus = sub; continue
            V = A["value"]; way = A.get("way")
            if "thing" in V:
                val, why = s.thing(V["thing"], E, s.t, taken=(sub,))
                if why: return undo({k: v for k, v in why.items() if k != "ids"})
                s.things[val]["place"] = True; s.see(val); V = {"thing": val}; key = s.things[val]["label"]
            else:
                key = V.get("text") or V.get("number")
                if "text" in V and V["text"].lower() not in s.things[sub]["names"]: s.things[sub]["names"].append(V["text"].lower())      # a thing is pointed at by what it is called, too
            if out["did"] != "told": out = {"did": "told", "told": out.get("told", 0)}
            E.append({"id": f"t{s.t}.{len(E)}c{out['told']}", "op": "assert", "origin": {"source": "talk", "at": str(s.t)}, "record": {"type": "claim", "thing": sub, "concept": concept, "value": V, "key": key, "witness": "user", "stage": "talk", "said": c["said"], **({"way": way} if way else {})}})
            for i, e in enumerate(E): e["id"] = f"t{s.t}.{out['told']}.{i}"
            r = s.own.tell(E)
            if not r["taken"]: return undo({"did": "lost", "why": r["why"]})
            s.see(sub); s.focus = sub; s.things[sub]["unread"] = False; out["told"] += 1
        if unread: out["unread"] = unread             # said aloud: so many sentences of the turn were not read
        return out
    def value(s, v):                                 # a value that holds -> {"label": how it is called, "way": how the thing stands to it}
        x = v["value"]; r = s.own.event(v["by"])["record"]
        return {"label": s.things[x["thing"]]["label"] if "thing" in x and x["thing"] in s.things else x.get("thing") or x.get("text") or x.get("number"), "way": r.get("way"), "by": v["by"]}
    def holds(s):                                    # all that holds in the talk -> [[the thing, the concept, the value]], as they are called
        out = []
        for a, T in s.things.items():
            for c in s.own.concepts:
                for v in s.own.holds(a, c)["values"]: out.append([T["label"], c, s.value(v)["label"]])
        return out
    def state(s): return {"v": 1, "things": s.things, "k": s.k, "n": s.n, "t": s.t, "last": s.last, "focus": s.focus}
    def restore(s, st):
        if not isinstance(st, dict) or st.get("v") != 1: raise ValueError("not a state of a talk read")
        s.things = {a: dict(T) for a, T in st["things"].items()}; s.k, s.n, s.t, s.last, s.focus = st["k"], st["n"], st["t"], st["last"], st["focus"]; return s
def selftest():
    import own
    C = own.declared([{"type": "concept", "concept": "місце", "kind": "name", "changes": True}, {"type": "concept", "concept": "ім'я", "kind": "name"}, {"type": "concept", "concept": "вік", "kind": "num", "changes": True}])
    N = lambda w, g="m", **k: {"how": "noun", "names": [w], "mods": [], "label": w, "agree": {"gender": [g], "number": ["sg"]}, "mine": False, **k}; P = lambda g: {"how": "pronoun", "agree": {"gender": [g], "number": ["sg"]}}
    tell = lambda sub, c, v, way=None: [{"said": "-", "alts": [{"act": "tell", "concept": c, "subject": sub, "value": v, **({"way": way} if way else {})}]}]; ask = lambda sub, c: [{"said": "-", "alts": [{"act": "ask", "concept": c, "subject": sub}]}]
    T = Talk(own.Own(C, lambda x: False)); L = lambda r: [v["label"] for v in r["values"]]
    assert T.hear(tell(N("ключ"), "місце", {"thing": N("шухляда", "f")}, "у"))["did"] == "told" and L(T.hear(ask(P("m"), "місце"))) == ["шухляда"] and T.hear(ask(P("f"), "місце"))["did"] == "unknown"
    assert T.hear(tell(P("m"), "місце", {"thing": N("сумка", "f")}, "в"))["did"] == "told" and T.holds() == [["ключ", "місце", "сумка"]] and T.hear(ask(N("телефон"), "місце"))["did"] == "unknown" and len(T.things) == 3
    assert T.hear(tell({"how": "speaker"}, "вік", {"number": "30"}))["did"] == "told" and T.hear(ask({"how": "speaker"}, "вік"))["values"][0]["label"] == "30" and ["я", "вік", "30"] in T.holds()
    a = N("ключ", mods=["від гараж"], label="ключ від гаража"); b = N("ключ", mods=["від дім"], label="ключ від дому"); U = Talk(own.Own(C, lambda x: False))
    assert U.hear(tell(a, "місце", {"thing": N("шафа", "f")}, "у"))["told"] == 1 and U.hear(tell(b, "місце", {"thing": N("стіл")}, "на"))["told"] == 1 and U.hear(ask(N("ключ"), "місце")) == {"did": "ask back", "of": ["ключ від гаража", "ключ від дому"]}
    assert L(U.hear(ask(b, "місце"))) == ["стіл"] and U.hear(tell(N("ключ"), "місце", {"thing": N("стіл")}, "на"))["did"] == "ask back" and len(U.own.log) == 6                # a turn that asks back keeps nothing
    k = len(T.own.log); assert T.hear(tell(N("ключ"), "місце", {"thing": N("полиця", "f")}, "на") + [{"said": "?", "alts": []}]) == {"did": "told", "told": 1, "unread": 1} and len(T.own.log) == k + 2 and T.hear([])["did"] == "lost"      # a sentence that was not read is said aloud
    r = T.hear(ask(N("ключ"), "місце")); assert L(r) == ["полиця"] and r["sure"] is False and T.hear([{"said": "?", "alts": []}]) == {"did": "lost", "why": "a sentence was not read", "unread": 1}; k = len(T.own.log)                              # and what is held of the thing spoken of last may be old
    assert T.hear(tell(N("книжка", "f"), "місце", {"thing": N("полиця", "f")}, "на") + tell({"how": "pronoun", "agree": {"number": ["pl"]}}, "місце", {"thing": {"how": "place"}}, "туди"))["did"] == "lost" and len(T.own.log) == k and "книжка" not in [x["label"] for x in T.things.values()]
    R = Talk(own.Own(C, lambda x: False)); R.own.restore(json.loads(json.dumps(T.own.state()))); R.restore(json.loads(json.dumps(T.state()))); assert R.holds() == T.holds() and L(R.hear(ask(P("m"), "місце"))) == ["полиця"]
    print("talk: the facts are kept and answered")
if __name__ == "__main__": selftest()
