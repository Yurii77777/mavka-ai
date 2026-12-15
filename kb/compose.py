# compose.py - the stack: a question that asks of a thing it does not name.
#
# "Де народився батько автора «Кобзаря»?" names a book. The author must be found, then his father, and only then the
# place. The flat model (kb/kb.py) reads a question as one bond of one thing; here a question may be a pile of bonds
# that wait: each waits for the thing the one under it leads to. That pile is the stack. It lives in one call and
# belongs to one question of one user: nothing of it is kept on the model (what is kept between the questions of a user
# is the working state, kb/session.py).
#
# Who knows the language: the teacher. A construction (kb/typed.py) is a run of words with one place for a thing - a name
# or another construction - and the bonds that lead from that thing to the thing the run means: "автора *" - автор;
# "країни де народився *" - місце народження, then країна. The model lays the runs over the question and knows no word
# of them. Paths over the graph are never searched: only the bonds that the words of the question license are followed.
#
# A plan: the place of the name (the anchor), the bonds from it outwards, the stretch of the question they take. What is
# left of the question outside the stretch asks the last bond in its own words ("Де народився ...?"), as a flat question
# does (kb/kb.py, asked), or nothing: then the thing the stretch means is the answer.
#
# Which reading is meant - the flat one or one of the plans - is learned, not declared: a conditional logit
# (kb/session.py, fit) over signs that do not look at whether the graph can finish the chain. Else a shortcut the graph
# knows well would be taken for what the man asked. Its lessons are the nested questions of the teacher, with their
# chains (stage "composition-fit").
#
# A chain is followed from the inside out by the ids of things. It ends in one of:
#   an answer            every bond was there
#   missing bond         the thing is found, the store has no such bond of it: said so, with the thing and the bond.
#                        An inner step is never given as the answer.
#   unlinked value       an inner bond leads to a word, not to a thing: the chain cannot go on
# How much a finished chain is to be believed is not the product of the beliefs of its bonds: that leaves out a plan
# read wrongly and a namesake. It is one logistic regression on the chains the model itself finished, each judged by
# weights that did not see it; a chain is right when every thing on it is the one meant. Until that regression has been
# checked on other questions (stage "composition-dev": at least GATE_N answers it calls facts, and the upper 95% bound
# of the wrong among them no more than GATE_BAD) a nested answer is never a fact: its level is "doubt".
#
# Not here, on purpose: a parser of the language, "і" and "або", comparing, counting, time, bonds read backwards.
#
# The file: data/kb/compose.npz.
#
# usage: python3 -I kb/compose.py fit data/kb data/tok.json                       fits the reading and the belief on the lessons poured
#        python3 -I kb/compose.py cover data/kb data/tok.json STAGE              the chains of the lessons, followed by the teacher's own plan: what the graph holds
#        python3 -I kb/compose.py exam data/kb data/tok.json NOTEBOOK [out=F]     an exam (kb/mark.py nested() reads the notebook)
#        python3 -I kb/compose.py data/kb data/tok.json "question" ...           the answers, with the chains
#        python3 kb/compose.py                                                   checks the mathematics
import sys, os, re, json, math, time, collections, statistics
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from lang import QUOTED
os.environ.setdefault("LIVE", "1")
POOL = 8                                             # how many things of a name are looked at before the noun of the class chooses ANCHORS of them
READER = os.environ.get("COMPOSE_READER") == "1"   # when the store lacks the last bond, may the text of the thing found be read for it; off: measured apart before it is trusted
DEEP = 3; BRANCHES = 8; PLANS = 24; ANCHORS = 3; FACT = 0.9; GATE_N = 60; GATE_BAD = 0.10
TOK = re.compile(r"[\w'’-]+")
Plan = collections.namedtuple("Plan", "span anchor hops kinds cls")      # span: the words of the question it takes [i, j); anchor: the words of the name [i, j); hops: the bonds, the innermost first; kinds: what the named thing is, when a noun of its class says it
SIGNS = ("flat", "flat: a name was read", "flat: it is a fact", "flat: its probability",
         "nested", "three bonds", "the share of the question the stretch takes", "the words outside ask a bond", "nothing is asked outside", "the name: its share among its namesakes",
         "the name is written as a name", "the name: how many words", "a word of the stretch lies in the name the flat reading read", "the kind of the named thing has the first bond",
         "the stretch is the longest laid", "the words outside are all taken", "a noun of its class says what the name is", "the thing most meant by the name is of that class", "the title of the thing says that class", "the title of the thing says another class", "the words outside hold a number", "how many words outside",
         "the word that asks the bond outside stands after the stretch", "the share of the words after the stretch", "a word of a run is written with a capital letter",
         "another plan reads a run of this one as a noun of the class of the named thing", "and things of that kind do not have the first bond",
         "a noun of a class stands outside the stretch", "the share of the words outside that neither ask nor name a class")
N = {n: i for i, n in enumerate(SIGNS)}
# ---- the constructions of the teacher, laid over a question
def constructions(kb):                               # {the first word: [(the words before the place, the words after it, the bonds)]}
    if not hasattr(kb, "_runs"):
        kb._runs = {}
        try:
            kb._classes = set(); kb._nouns = set()
            for words, emit, kd, cls in kb.t.execute("select words, emit, kinds, cls from construction order by eid"):
                w = words.split(); k = w.index("*"); kb._classes.add(cls)
                if emit == "[]" and kd and k == 1 and len(w) == 2: kb._nouns.add(w[0])      # a noun of a class, in a form of its own ("гурт", "місто")
                if k: kb._runs.setdefault(w[0], []).append((tuple(w[:k]), tuple(w[k + 1:]), tuple(json.loads(emit)), (tuple(x for x in (kd or "").split(",") if x), cls)))
        except Exception: pass
    return kb._runs
def names(kb):
    return kb.names()
def titles_with(kb, terms):
    idx = kb.titleindex()[0]
    return set.intersection(*(set(idx.get(x, ())) for x in terms)) if terms else set()


def description(kb, a):
    """Words distinguishing a registered title from its short name, in either order."""
    title, label = kb.name(a), kb.label(a)
    if not label or len(title) <= len(label): return set()
    if title.startswith(label) and not title[len(label)].isalnum():
        rest = title[len(label):]
    elif title.endswith(label) and not title[-len(label)-1].isalnum():
        rest = title[:-len(label)]
    else:
        return set()
    return set(TOK.findall(rest.lower().strip("-")))


def class_score(kb, a, cls):
    words = description(kb, a) if cls else set()
    if not words: return 0
    if set(cls.split()) <= words: return 1
    return -1 if words & kb._classes else 0


def qualified(kb, title, cls):
    """Look beyond the ranked shortlist. Missing edges cannot eliminate namesakes."""
    def quoted(t):
        return QUOTED.sub(lambda m: '«' + m[0][1:-1] + '»', t)
    terms = set(common.stems(title)) | set(common.stems(cls))
    if not terms: return None
    candidates = titles_with(kb, terms)
    if len(candidates) > 512: return None
    wanted, words = quoted(title), set(cls.split())
    matches = [a for a in candidates if quoted(kb.label(a)) == wanted and words <= description(kb, a)]
    # A more specific variant (edition, year, ...) is not uniquely implied
    # when the unqualified title also exists.
    if len(matches) == 1 and words < description(kb, matches[0]):
        matches.extend(a for a, in kb.t.execute("select num from thing where title in (?,?) limit 2", (title, wanted)))
    return sorted(set(matches))


def name_spans(low, i, quoted_end=None):
    """Longest first. A quoted name can also exceed the normal window."""
    for n in ([quoted_end - i] if quoted_end else range(min(8, len(low) - i), 0, -1)):
        yield i + n, " ".join(low[i:i + n])


def name_at(kb, low, i, memo):                       # the name that begins at the word i -> (its end, [(thing, share)], how often it is said); or None
    if i in memo: return memo[i]                     # the longest run people use as a name; a run in quotation marks is one name, whole or not at all
    out = None; nm = names(kb); j = memo.get("quoted", {}).get(i)
    for end, name in name_spans(low, i, j):
        rows = nm.execute("select art, n from name where name = ? order by n desc", (name,)).fetchall(); tot = sum(r[1] for r in rows)
        if tot >= (1 if j else 5): out = (end, [(a, k / tot) for a, k in rows[:POOL]], tot); break
    if out is None and j:                            # a quoted name in a form the book of names has not met: the things whose title is made of the same words
        from kb import stems
        _, tst, npass = kb.titleindex(); st = set(stems(" ".join(low[i:j]))); A = titles_with(kb, st)
        A = sorted((a for a in A if len(set(tst[a]) - st) <= 1), key=lambda a: (len(set(tst[a]) - st), -npass[a]))[:POOL]
        if A: tot = sum(npass[a] + 1 for a in A); out = (j, [(a, (npass[a] + 1) / tot) for a in A], 0)
    memo[i] = out; return out
def lay(kb, low, i, memo, deep=0):                   # -> [(end, anchor, bonds, class, classes qualify only names)]
    out = []; nrm = memo.setdefault("nrm", [w.replace("’", "'") for w in low])     # one apostrophe for the runs of the teacher
    for pre, post, emit, kd in constructions(kb).get(nrm[i], ()) if i < len(low) else ():
        k = i + len(pre)
        if tuple(nrm[i:k]) != pre or k >= len(low): continue
        inner = list(lay(kb, low, k, memo, deep + 1)) if deep < DEEP + 2 else []
        nm = name_at(kb, low, k, memo)
        if nm: inner.append((nm[0], (k, nm[0]), (), None, True))
        for j, anchor, hops, kinds_, complete in inner:
            if tuple(nrm[j:j + len(post)]) == post and len(hops) + len(emit) <= DEEP:
                # A class can describe a name. Wrapped around a chain, an empty
                # construction may have swallowed a question about its result.
                out.append((j + len(post), anchor, hops + emit, kd if kinds_ is None and not emit else kinds_ or (),
                            complete and (not hops or bool(emit))))
    return out

def name_tokens(q):
    M = list(TOK.finditer(q)); toks = [m.group() for m in M]; low = [w.lower() for w in toks]; memo = {"quoted": {}, "titles": {}, "matches": M}
    for m in QUOTED.finditer(q):
        I = [k for k, t in enumerate(M) if m.start() < t.start() and t.end() < m.end()]
        if I:
            memo["quoted"][I[0]] = I[-1] + 1
            memo["titles"][I[0], I[-1] + 1] = m[0][1:-1].strip()
    return toks, low, memo


def plans(kb, q):                                    # -> (the words of the question, [Plan]): every stretch of the question a construction of the teacher can be laid over
    toks, low, memo = name_tokens(q)
    out = {}
    for i in range(len(low)):
        for j, anchor, hops, kd, complete in lay(kb, low, i, memo):
            kd = kd or ((), None); k = (anchor, hops, kd); p = Plan((i, j), anchor, hops, tuple(kd[0]), kd[1])
            if complete and (not memo["titles"] or (len(memo["titles"]) == 1 and anchor in memo["titles"])):
                memo.setdefault("complete", set()).add(p)
            if k not in out or j - i > out[k].span[1] - out[k].span[0]: out[k] = p
    return toks, sorted(out.values(), key=lambda p: (p.span[0] - p.span[1], p.span[0]))[:PLANS], memo
# ---- the readings of a question and their signs
def kinds(kb):
    if not hasattr(kb, "_kinds"):
        import session, choose
        f = os.path.join(kb.d, "kinds.json"); choose.whole(*session.FITS(kb.d)); kb._kinds = {}
        if os.path.exists(f):
            with open(f, encoding="utf-8") as source: kb._kinds = json.load(source)      # a file of the fit of kb/session.py: read when the set of that fit is whole
    return kb._kinds
def has(kb, a, f):                                   # how usual the bond is for things of the kind of a (kb/session.py, kinds): 0..1
    ref = kb.referent(a); row = kinds(kb).get(f)
    return max((row.get(k, 0.0) for k in ((ref[0] if ref else "") or "-").split(",")), default=0.0) if row else 0.0
def readings(kb, q, flat):                           # -> [{"kind", "x", ...}]: the flat reading first, then one for each plan
    from kb import stems
    x = np.zeros(len(SIGNS)); named = getattr(kb, "_named", None); nm = getattr(kb, "_name", None)
    x[:4] = 1.0, float(named is not None), float(bool(flat) and flat.get("level") == "sure"), float((flat or {}).get("p", (flat or {}).get("conf", 0.0)))
    out = [{"kind": "flat", "x": x}]; toks, P, memo = plans(kb, q); low = [w.lower() for w in toks]; span = nm[0].lower().split() if nm else []
    at = next((set(range(i, i + len(span))) for i in range(len(low) - len(span) + 1) if low[i:i + len(span)] == span), set()) if span else set()
    longest = max((p.span[1] - p.span[0] for p in P), default=0); seen = set()
    for p in P:
        end, cands, tot = memo[p.anchor[0]]; ofkind = lambda a: bool(p.kinds) and bool(set(((kb.referent(a) or ("",))[0] or "").split(",")) & set(p.kinds))
        def score(a):
            return class_score(kb, a, p.cls)
        top = ofkind(cands[0][0]); cands = sorted(cands, key=lambda c: (-score(c[0]), not ofkind(c[0]), -c[1]))[:ANCHORS]; a0 = cands[0][0]; rest = toks[:p.span[0]] + toks[p.span[1]:]; qo = " ".join(rest)
        fo, vo = kb.asked(qo, a0) if rest else (None, 0.0); outer = bool(fo and vo > 0)
        by = max(getattr(kb, "_paths", None) or [{"v": 0, "word": None}], key=lambda t_: t_["v"]).get("word") if outer else None; after = toks[p.span[1]:]      # do the words outside ask a bond; which one, the thing the chain comes to will say
        if not 2 <= len(p.hops) + outer <= DEEP: continue      # one bond is a flat question; more than DEEP is not followed
        key = (tuple(a for a, _ in cands), p.hops, outer, p.kinds)
        if key in seen: continue
        seen.add(key); x = np.zeros(len(SIGNS)); cue = set(range(p.span[0], p.anchor[0])) | set(range(p.anchor[1], p.span[1])); at0 = q.find(toks[p.anchor[0]]); raw = q[at0 - 1] if at0 > 0 else ""
        x[N["nested"]] = 1.0; x[N["three bonds"]] = float(len(p.hops) + outer == 3); x[N["the share of the question the stretch takes"]] = (p.span[1] - p.span[0]) / max(len(toks), 1)
        x[N["the words outside ask a bond"]] = min(vo, 1.0) if outer else 0.0; x[N["nothing is asked outside"]] = float(not outer)
        x[N["the name: its share among its namesakes"]] = cands[0][1]; x[N["the name is written as a name"]] = float(toks[p.anchor[0]][:1].isupper() or raw in "«\"“„")
        x[N["the name: how many words"]] = min(p.anchor[1] - p.anchor[0], 4) / 4; x[N["a word of the stretch lies in the name the flat reading read"]] = float(bool(cue & at))
        x[N["the kind of the named thing has the first bond"]] = has(kb, a0, p.hops[0]) if p.hops else 0.0; x[N["the stretch is the longest laid"]] = float(p.span[1] - p.span[0] == longest)
        x[N["the words outside are all taken"]] = float(not rest); x[N["a noun of its class says what the name is"]] = float(bool(p.kinds)); x[N["the thing most meant by the name is of that class"]] = float(top); x[N["the title of the thing says that class"]] = float(score(a0) > 0); x[N["the title of the thing says another class"]] = float(score(a0) < 0)
        x[N["the word that asks the bond outside stands after the stretch"]] = float(bool(by) and by in stems(" ".join(after)) and by not in stems(" ".join(toks[:p.span[0]])))
        x[N["the share of the words after the stretch"]] = len(after) / max(len(toks), 1); x[N["a word of a run is written with a capital letter"]] = float(any(toks[k][:1].isupper() for k in cue if k > 0))
        x[N["another plan reads a run of this one as a noun of the class of the named thing"]] = float(any(o.anchor == p.anchor and o.kinds and len(o.hops) < len(p.hops) and set(((kb.referent(a0) or ("",))[0] or "").split(",")) & set(o.kinds) for o in P))
        x[N["and things of that kind do not have the first bond"]] = x[N["another plan reads a run of this one as a noun of the class of the named thing"]] * (1.0 - (has(kb, a0, p.hops[0]) if p.hops else 0.0))
        lw = [w.lower() for w in rest]; forms = kb.forms(qo) if rest else []; fm = {w for w, rd in forms}
        x[N["a noun of a class stands outside the stretch"]] = float(any(w in kb._nouns for w in lw)); x[N["the share of the words outside that neither ask nor name a class"]] = sum(w not in kb._nouns and w not in fm for w in lw) / max(len(lw), 1)
        x[N["the words outside hold a number"]] = float(any(w.isdigit() for w in rest)); x[N["how many words outside"]] = min(len(rest), 8) / 8
        asks = {w for w, rd in forms if any(t[0] == "ask" for t in rd)}
        first, end = p.anchor
        # A longer class wrapper may have consumed the noun being asked for.
        # Keep the fitted reading, but require a complete parse for the proof.
        complete = memo.get("complete", ())
        inner = p._replace(span=(p.span[0]+1, p.span[1]))
        recover = outer and p not in complete and inner in complete
        out.append({"kind": "chain", "x": x, "plan": p, "anchors": [a for a, _ in cands], "share": cands[0][1], "hops": p.hops, "outer": qo if outer else None,
                    "title": memo["titles"].get(p.anchor),
                    "written": q[memo["matches"][first].start():memo["matches"][end-1].end()],
                    "complement": " ".join(toks[:inner.span[0]] + after) if recover else None,
                    "complete": recover or (p in complete and (outer or all(w in asks for w in lw)))})
    return out
# ---- following a chain
def bonds(kb, a, f, least=0.5):                      # the believed values of one bond of one thing, the most believed first -> [{"dst", "key", "val", "p", "fact", "n"}]
    return [dict(zip(("dst", "key", "val", "p", "fact", "n"), r)) for r in kb.graph().execute("select dst, key, val, p, fact, n from edge where src = ? and concept = ? and p >= ? order by p desc, n desc, key", (a, f, least))]
def execute(kb, anchors, hops, most=BRANCHES):       # the things the name may be, the bonds outwards -> {"ends": [(the thing the chain came to, the chain)], "stops": [where the others ended], "cut": a branch was dropped}
    live = [(a, []) for a in anchors]; stops = []; cut = False
    for k, f in enumerate(hops):
        nxt = []; seen = set()
        for a, tr in live:
            rows = bonds(kb, a, f)
            if not rows: stops.append({"why": "missing bond", "thing": a, "concept": f, "trace": tr}); continue
            for r in rows:
                step = tr + [{"thing": a, "concept": f, **r}]; v = ("#", r["dst"]) if r["dst"] is not None else ("=", r["key"], a)
                if r["dst"] is None and k < len(hops) - 1: stops.append({"why": "unlinked value", "thing": a, "concept": f, "value": r["key"], "trace": step}); continue
                if v in seen: continue
                seen.add(v); nxt.append((r["dst"], step))
        if len(nxt) > most: nxt = nxt[:most]; cut = True
        live = nxt
        if not live: break
    return {"ends": live, "stops": stops, "cut": cut}
def says(kb, tr):                                    # a chain in words: "Кобзар (збірка) -автор-> Шевченко Тарас Григорович -батько-> ..."
    return kb.name(tr[0]["thing"]) + "".join(f" -{s_['concept'] or 'the text'}-> " + (kb.name(s_["dst"]) if s_["dst"] is not None else str(s_["val"] or s_["key"])) for s_ in tr) if tr else ""
def chain(kb, R, reader=False):                      # a nested reading -> its answer (the shape of kb/kb.py) or how it stopped
    import choose
    E = execute(kb, R["anchors"], R["hops"]); A = []; stops = list(E["stops"]); qo = R.get("outer"); ch = None
    if qo:
        if not hasattr(kb, "_choice"): kb._choice = choose.load(kb.d)
        ch = kb._choice
    for a, tr in E["ends"]:
        if not qo:                                   # nothing is asked outside: the thing the chain came to is the answer
            A.append(tr); continue
        if a is None: stops.append({"why": "unlinked value", "thing": tr[-1]["thing"], "concept": tr[-1]["concept"], "value": tr[-1]["key"], "trace": tr}); continue
        G = choose.graph_side(kb, qo, {"things": [a]}); pg = choose.prob(ch.g, G[1]) if G and ch else 0.0      # the last bond is asked in the words of the question, of the thing found: as a turn of a talk is (kb/session.py)
        r = G[0] if G and (pg >= 0.5 or not ch) else ch.pick(kb, qo, {"things": [a]}) if reader and ch else None      # the graph's answer when it is likelier right than wrong (kb/choose.py); else, when allowed, the text of the thing
        if r is not None and not (G and r is G[0]) and r.get("p", 0.0) < 0.5: r = None      # the text is believed by the same rule: an answer likelier wrong than right is no answer
        if r and r.get("bond"): A.append(tr + [{"thing": a, "concept": r["bond"], "dst": r.get("dst"), "key": r["key"], "val": r["key"], "p": r["conf"], "fact": int(r["level"] == "sure"), "n": r.get("witnesses") or 0}])
        elif r: A.append(tr + [{"thing": a, "concept": None, "dst": None, "key": r["key"], "val": r["key"], "p": r["conf"], "fact": 0, "n": 0, "read": True}])      # the store has no such bond: the text of the thing was read
        else: stops.append({"why": "missing bond", "thing": a, "concept": kb.asked(qo, a)[0] or "?", "trace": tr})
    A = [tr for tr in A if tr]
    if not A:
        st = min(stops, key=lambda s_: (-len(s_["trace"]), R["anchors"].index(s_["trace"][0]["thing"] if s_["trace"] else s_["thing"]) if (s_["trace"][0]["thing"] if s_["trace"] else s_["thing"]) in R["anchors"] else 9)) if stops else None
        return {"key": "", "level": "none", "reading": "chain", "stopped": st and {**st, "says": (says(kb, st["trace"]) + "; " if st["trace"] else "") + f"{st['why']}: {kb.name(st['thing'])} - {st['concept']}"}, "hops": R["hops"],
                "thing": st["thing"] if st else None, "concept": st["concept"] if st else None, "dst": None}      # the thing that was found stays: the next question of the talk may be about it
    tr = A[0]; last = tr[-1]; key = kb.label(last["dst"]) if last["dst"] is not None else last["key"]
    rivals = [t for t in A[1:] if (t[-1]["dst"], t[-1]["key"]) != (last["dst"], last["key"])]
    return {"key": key, "answer": says(kb, tr), "source": kb.name(tr[0]["thing"]), "articles": 1, "conf": min(s_["p"] for s_ in tr), "level": "doubt", "confirmed": None, "others": [kb.label(t[-1]["dst"]) if t[-1]["dst"] is not None else t[-1]["key"] for t in rivals][:3],
            "passages": 0, "forms": {key: 1}, "kind": kb.concept_types().get(last["concept"]), "bond": last["concept"], "witnesses": last["n"], "thing": last["thing"], "concept": last["concept"], "dst": last["dst"],
            "reading": "chain", "chain": tr, "hops": R["hops"], "rivals": len(rivals), "cut": E["cut"], "nfact": sum(bool(s_["fact"]) for s_ in tr), "read": bool(last.get("read"))}
# ---- the model: which reading, and how much a finished chain is believed
class Model:
    def __init__(s, f): z = np.load(f); s.w = z["w"]; s.fact = (z["fmu"], z["fsd"], z["fw"], float(z["fb"])) if "fw" in z and bool(z["gate"]) else None
def load(kb):
    if not hasattr(kb, "_compose"): import choose; f = os.path.join(kb.d, "compose.npz"); kb._compose = Model(choose.whole(f)) if os.path.exists(f) and os.environ.get("COMPOSE") != "0" else None
    return kb._compose
def fx(r, p, lead, R):                               # the signs of a finished chain, for the belief in it
    x = R["x"]; own = [float(x[N[n]]) for n in ("the name is written as a name", "a noun of its class says what the name is", "the title of the thing says that class", "the kind of the named thing has the first bond",
                                                 "the share of the question the stretch takes", "the stretch is the longest laid", "the words outside ask a bond", "the name: how many words")]
    return [p, lead, float(len(r["chain"]) == 3), r["conf"], float(r["rivals"] > 0), R["share"], float(r["nfact"] == len(r["chain"])), float(r["cut"]), float(r["read"]), r["nfact"] / len(r["chain"]), float(r["chain"][0]["thing"] == R["anchors"][0])] + own
def answer(kb, q, w=None, flat=None, reader=None, *, context=None):                # the answer to a question, nested or flat. The stack is here, in the locals of this call.
    import session, choose
    M = load(kb) if w is None else None; w = M.w if M else w
    if flat is None: flat = kb.answer(q)
    if w is None or not constructions(kb): return flat
    R = readings(kb, q, flat)
    if len(R) < 2: return flat
    p = session.probs(w, np.array([r["x"] for r in R])); o = np.argsort(-p); k = int(o[0]); lead = float(p[o[0]] - p[o[1]])
    if k == 0:
        if flat: flat = dict(flat); flat["reading"] = "flat"; flat["nested"] = len(R) - 1
        return flat
    selected = R[k]
    if context is not None:
        context.update(cls=selected["plan"].cls, outer=selected["complement"] or selected["outer"],
                       complete=selected["complete"], title=selected["title"],
                       written=selected["written"], anchors=selected["anchors"])
        if context["complete"] and context["title"] and context["cls"]:
            # In conversation we can ask which one. Resolve the name before
            # traversal so that a missing edge cannot pick a different object.
            matches = qualified(kb, context["title"], context["cls"])
            possible = matches or [a for a in selected["anchors"] if class_score(kb, a, context["cls"]) >= 0]
            if matches is None or len(matches) > 1 or not possible:
                options = [kb.name(a) for a in matches] if matches and len(matches) <= 4 else []
                if options:
                    context["choice"] = (tuple(matches), tuple(selected["hops"]), float(p[k]))
                return dict(clarify=True, key="", level="none", of=options)
            selected = dict(selected, anchors=possible)
    r = chain(kb, selected, reader=READER if reader is None else reader); r["pr"] = float(p[k]); r["lead"] = lead; r["plan"] = R[k]["plan"]
    if r["key"]:
        r["fx"] = fx(r, float(p[k]), lead, R[k])
        if M and M.fact is not None and choose.prob(M.fact, r["fx"]) >= FACT: r["level"] = "sure"; r["confirmed"] = r["key"]
    return r
# ---- the lessons of the teacher: fitting, the cover of the graph, the exam
def poured(kb, stage):                               # -> [{"q", "key", "reading", "anchor", "steps": [(concept, thing or None)]}]
    return [{"q": q, "key": k, "reading": rd, "anchor": a, "steps": [tuple(x) for x in json.loads(st)]} for q, k, rd, a, st in kb.graph().execute("select q, key, reading, anchor, steps from composition where stage = ? order by eid", (stage,))]
def notebook(kb, path):                              # a notebook of the teacher (an exam is never poured) -> the same lessons
    import mark
    art = lambda t: (kb.c.execute("select id from art where title = ?", (t,)).fetchone() or (None,))[0] if t else None
    return [{"q": t["q"], "key": t["key"], "reading": t["kind"], "anchor": art(t["anchor"]), "steps": [(f, art(v)) for f, v in t["steps"]], "hopq": t.get("hopq")} for t in mark.nested(path)]
def odd(T):                                          # the readings of a notebook that the measure does not know (kb/typed.py names the three it counts)
    import typed
    return sorted({t["kind"] for t in T} - set(typed.READINGS))
def meant(t, R):                                     # the reading the teacher meant, among the readings -> its number; None - no plan was laid for it
    if t["reading"] != "chain": return 0
    hops = tuple(f for f, _ in t["steps"])           # the plan is judged by its build: the named thing, the bonds inside, whether a bond is asked outside
    return next((j for j, r in enumerate(R) if j and t["anchor"] in r["anchors"] and r["hops"] == (hops[:-1] if r["outer"] else hops)), None)
def family(t): return t["anchor"] if t["anchor"] is not None else hash(t["q"])      # questions of one named thing go to one part: a chain is not judged by weights that saw its paraphrase
def parts(T, k=5):
    fam = {}
    for t in T: fam.setdefault(family(t), len(fam))
    return [fam[family(t)] % k for t in T]
def gold(kb, t, R=None):                             # the teacher's own plan, followed: with the teacher's thing; or, R the readings of the model, with the things the model itself read the name as
    hops = tuple(f for f, _ in t["steps"]); A = [t["anchor"]]
    if R is not None:                                # the first plan of the model with the teacher's bonds: its things, in its order. The teacher's thing is not looked at
        A = next((r["anchors"] for r in R[1:] if r["hops"] == (hops[:-1] if r["outer"] else hops)), None)
        if A is None: return None
    return chain(kb, {"anchors": A, "hops": hops, "share": 1.0, "outer": None})
def exact(t, r):                                     # is the finished chain the one meant: every thing on it the teacher's
    tr = r.get("chain") or []
    return len(tr) == len(t["steps"]) and tr[0]["thing"] == t["anchor"] and all(s_["concept"] == f and (v is None or s_["dst"] == v) for s_, (f, v) in zip(tr, t["steps"]))
def upper(bad, n, z=1.645):                          # the upper bound of a share, one-sided 95% (Wilson)
    if not n: return 1.0
    p = bad / n; d = 1 + z * z / n; return (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d
def drawn(fam, full, flat, r, times=2000):           # the gain over flat with the families drawn again -> the gains, sorted. Families are of different sizes:
    out = []                                         # a draw is divided by the questions it drew, not by the questions of the notebook
    for _ in range(times):
        I = [i for k in r.integers(0, len(fam), len(fam)) for i in fam[k]]; out.append(sum(int(full[i]) - int(flat[i]) for i in I) / len(I))
    return sorted(out)
def walk(kb, T, w, memo, live=False):                # the lessons, answered -> [(right, the answer, the lesson, ms flat, ms in all)]; w: the weights of the reading (a fit); live: the model as it answers, with what it loads
    import mark
    out = []
    for t in T:
        t0 = time.perf_counter(); flat = memo[t["q"]] if t["q"] in memo else memo.setdefault(t["q"], kb.answer(t["q"])); t1 = time.perf_counter()
        kb.byname(t["q"]); r = answer(kb, t["q"], flat=flat) if live else answer(kb, t["q"], w=w, flat=flat) if w is not None else flat; t2 = time.perf_counter()
        out.append((bool(r) and bool(r.get("key")) and mark.right(r["key"], t["key"]), r, t, (t1 - t0) * 1000, (t2 - t0) * 1000))
    return out
def check():
    class G:
        def __init__(s): s.E = {(1, "автор"): [(2, "ш", "Ш", 0.9, 1, 3)], (2, "батько"): [(3, "г", "Г", 0.8, 1, 2), (4, "х", "Х", 0.6, 0, 1)], (3, "рік"): [(None, "1781", "1781", 0.7, 1, 1)], (2, "слово"): [(None, "поет", "поет", 0.9, 1, 1)]}
        def execute(s, q, a): return s.E.get((a[0], a[1]), [])
    class K:
        def graph(s): return G()
    kb = K(); E = execute(kb, [1], ("автор", "батько"))
    assert [a for a, _ in E["ends"]] == [3, 4] and not E["stops"] and [x["thing"] for x in E["ends"][0][1]] == [1, 2]                 # two bonds, the more believed value first
    E = execute(kb, [1], ("автор", "батько", "рік")); assert len(E["ends"]) == 1 and E["ends"][0][1][-1]["key"] == "1781" and E["stops"][0]["why"] == "missing bond" and E["stops"][0]["thing"] == 4
    E = execute(kb, [1], ("автор", "мати")); assert not E["ends"] and E["stops"] == [{"why": "missing bond", "thing": 2, "concept": "мати", "trace": E["stops"][0]["trace"]}] and len(E["stops"][0]["trace"]) == 1    # the inner step is found, the outer is missing: no answer
    E = execute(kb, [1], ("автор", "слово", "рік")); assert not E["ends"] and E["stops"][0]["why"] == "unlinked value" and E["stops"][0]["thing"] == 2      # a word cannot be the thing of the next bond
    E = execute(kb, [9, 1], ("автор", "батько")); assert len(E["ends"]) == 2 and E["stops"][0]["thing"] == 9                                  # a namesake with no such bond falls away
    assert execute(kb, [1], ("автор", "батько"), most=1)["cut"]
    assert upper(0, 60) < 0.05 and upper(3, 60) > 0.10 > upper(2, 60) - 0.02 and upper(0, 0) == 1.0
    T = [{"anchor": 1, "q": "a"}, {"anchor": 1, "q": "b"}, {"anchor": 2, "q": "c"}, {"anchor": None, "q": "d"}]; P = parts(T); assert P[0] == P[1] and len(P) == 4
    t = {"reading": "chain", "anchor": 1, "steps": [("автор", 2), ("батько", None)]}; R = [{"kind": "flat"}, {"hops": ("автор",), "anchors": [1], "outer": None}, {"hops": ("автор", "батько"), "anchors": [5, 1], "outer": None}, {"hops": ("автор",), "anchors": [1], "outer": "Хто батько"}]
    assert meant(t, R) == 2 and meant(t, R[:2] + R[3:]) == 2 and meant({**t, "anchor": 7}, R) is None and meant({**t, "reading": "flat"}, R) == 0
    assert exact(t, {"chain": [{"thing": 1, "concept": "автор", "dst": 2}, {"thing": 2, "concept": "батько", "dst": 3}]}) and not exact(t, {"chain": [{"thing": 1, "concept": "автор", "dst": 8}, {"thing": 8, "concept": "батько", "dst": 3}]})
    dif = drawn([[0], [1, 2, 3]], [1, 1, 1, 1], [0, 0, 0, 0], np.random.default_rng(1), 200); assert dif[0] == dif[-1] == 1.0      # every question gained: every draw says +1, whichever families it drew
    dif = drawn([[0], [1, 2, 3]], [1, 0, 0, 0], [0, 0, 0, 0], np.random.default_rng(1), 200); assert set(dif) == {0.0, 0.25, 1.0}
    assert odd([{"kind": "chain"}, {"kind": "flat"}, {"kind": "unsupported"}]) == [] and odd([{"kind": "chain"}, {"kind": "chains"}, {"kind": "Flat"}]) == ["Flat", "chains"]      # a reading no line of the exam counts is named
    import tempfile
    with tempfile.TemporaryDirectory() as t_:        # a file of a fit that was stopped half in place is not read (kb/choose.py, whole)
        K_ = type("K", (), {"d": t_}); assert load(K_()) is None and kinds(K_()) == {}; refused = 0
        for mark_, read_ in ((".new.compose.npz", load), (".none.kinds.json", kinds), (".old.session.npz", kinds)):
            open(os.path.join(t_, mark_), "w").close(); open(os.path.join(t_, "compose.npz"), "w").close()
            try: read_(K_())
            except SystemExit: refused += 1
            os.remove(os.path.join(t_, mark_))
        assert refused == 3
    print("compose: the mathematics holds")
if __name__ == "__main__":
    if len(sys.argv) < 2: check(); sys.exit()
    from kb import KB
    import mark, session, choose
    cmd = sys.argv[1]
    need = {"cover": 5, "fit": 4}.get(cmd)           # the arguments first: the model is opened only by a command that is whole
    if need and (len(sys.argv) != need or not os.path.isdir(sys.argv[2]) or not os.path.isfile(sys.argv[3])): sys.exit("usage: compose.py cover data/kb data/tok.json STAGE | fit data/kb data/tok.json     the model is not opened, nothing is written")
    if cmd == "cover":                               # the first slice: with the plan given, how many chains does the graph finish, and where do the others end
        kb = KB(*sys.argv[2:4]); T = [t for t in poured(kb, sys.argv[4]) if t["reading"] == "chain"]; why = collections.Counter(); ok = 0; ex = 0
        for t in T:
            r = gold(kb, t); good = bool(r["key"]) and mark.right(r["key"], t["key"]); ok += good; ex += good and exact(t, r)
            why[(len(t["steps"]), "right" if good else "wrong value" if r["key"] else r["stopped"]["why"] + (f" at step {len(r['stopped']['trace']) + (r['stopped']['why'] == 'missing bond')}" if r.get("stopped") else ""))] += 1
        print(f"{sys.argv[4]}: {len(T)} chains; the teacher's plan and thing, followed over the graph: right {ok}, of them by the very chain {ex}")
        for k, n in sorted(why.items()): print(f"    {k[0]} bonds: {k[1]:40s} {n}")
    elif cmd == "fit":
        kb = KB(*sys.argv[2:4]); f = os.path.join(kb.d, "compose.npz")
        kb._compose = None; T = poured(kb, "composition-fit"); memo = {}; E = []; lost = 0; part = parts(T)
        for t in T:
            flat = memo.setdefault(t["q"], kb.answer(t["q"])); kb.byname(t["q"]); R = readings(kb, t["q"], flat); y = meant(t, R); t["R"] = len(R)
            if y is None: lost += 1; E.append(None)
            else: E.append((np.array([r["x"] for r in R]), y))
        L = [e for e in E if e and len(e[0]) > 1]
        if len({pk for e, pk in zip(E, part) if e and len(e[0]) > 1}) < 2: sys.exit(f"the stage composition-fit gave {len(T)} lessons, {len(L)} of them with a choice to learn, in fewer than two parts: nothing to fit, compose.npz is left as it is")
        w = session.fit(L); hit = sum(int(np.argmax(session.probs(w, X))) == y for X, y in L)
        print(f"the lessons: {len(T)} (chains {sum(t['reading'] == 'chain' for t in T)}); a plan was laid over {sum(t['R'] > 1 for t in T)}; no plan for the chain meant: {lost}; lessons of the choice: {len(L)}")
        W = []; P = 0
        for k in range(5):                           # every lesson answered by weights fitted on the other four parts
            wk = session.fit([e for e, pk in zip(E, part) if e and len(e[0]) > 1 and pk != k]); P += sum(int(np.argmax(session.probs(wk, e[0]))) == e[1] for e, pk in zip(E, part) if e and len(e[0]) > 1 and pk == k)
            W += walk(kb, [t for t, pk in zip(T, part) if pk == k], wk, memo)
        print(f"  the reading meant is chosen: on the lessons themselves {hit}/{len(L)}; each judged by the other four parts {P}/{len(L)}")
        for n, x in zip(SIGNS, w): print(f"    {x:+.3f}  {n}")
        F = [(x[1]["fx"], x[0] and exact(x[2], x[1])) for x in W if x[1] and x[1].get("reading") == "chain" and x[1].get("key")]
        print(f"  answered by the other four parts: right {sum(x[0] for x in W)}/{len(W)}; flat as it is {sum(bool(memo[t['q']]) and mark.right(memo[t['q']]['key'], t['key']) for t in T)}; chains finished {len(F)}, right by the very chain {sum(y for _, y in F)}")
        m = choose.fit([a for a, _ in F], [float(y) for _, y in F]) if len(F) >= 20 and 0 < sum(y for _, y in F) < len(F) else None
        D = poured(kb, "composition-dev"); gate = False
        if D and m:                                  # the gate: other questions, the model as it will answer; are its facts facts
            V = walk(kb, D, w, {}); C = [(choose.prob(m, x[1]["fx"]), x[0] and exact(x[2], x[1])) for x in V if x[1] and x[1].get("reading") == "chain" and x[1].get("key")]
            n = sum(pr >= FACT for pr, _ in C); bad = sum(pr >= FACT and not y for pr, y in C); gate = n >= GATE_N and upper(bad, n) <= GATE_BAD
            for b in (0.6, 0.7, 0.8, 0.9, 0.95): k = [y for pr, y in C if pr >= b]; print(f"    P >= {b}: {len(k)} chains, not the very chain {sum(not y for y in k)}, the upper bound {upper(sum(not y for y in k), len(k)):.3f}")
            print(f"  the development questions: {len(D)}, right {sum(x[0] for x in V)}; chains finished {len(C)}, right by the very chain {sum(y for _, y in C)}")
            print(f"  the gate of the fact: {n} answers at P >= {FACT}, wrong {bad}, the upper bound {upper(bad, n):.3f}; wanted at least {GATE_N} and no more than {GATE_BAD}: " + ("it holds: such answers are facts" if gate else "it does not hold: a nested answer stays a doubt"))
        choose.put({f: choose.npz(w=w, gate=gate, **({"fmu": m[0], "fsd": m[1], "fw": m[2], "fb": m[3]} if m else {}))}); print(f"  written: {f}")      # only now, all fitted and the gate checked: the weights that were there stay till then
    elif cmd == "exam":
        if len(sys.argv) < 5: sys.exit("exam: a store, a tokenizer and a notebook are needed, then maybe out=FILE")
        path = sys.argv[4]; out = next((a[4:] for a in sys.argv[5:] if a.startswith("out=")), None); none = [x for x in sys.argv[2:5] if not os.path.exists(x)] + ([os.path.dirname(os.path.abspath(out))] if out and not os.path.isdir(os.path.dirname(os.path.abspath(out))) else [])
        if none: sys.exit(f"exam: not there: {', '.join(none)}; the model is not opened, nothing is written")      # all is checked before the model opens
        no = mark.apart(out, [sys.argv[3], path], [sys.argv[2]]) if out else None      # the report is not written over the notebook, the tokenizer or a file of the store (kb/mark.py)
        if no: sys.exit(f"exam: {no}: the model is not opened, nothing is written")
        if not mark.nested(path): sys.exit(f"exam: {path} holds no question: the model is not opened, nothing is written")
        if odd(mark.nested(path)): sys.exit(f"exam: {path} has the reading «{'», «'.join(odd(mark.nested(path)))}»; the measure counts: chain, flat, unsupported. The model is not opened, nothing is written")
        kb = KB(*sys.argv[2:4]); T = notebook(kb, path); M = load(kb)
        if M is None: sys.exit("no compose.npz: fit first")
        W = walk(kb, T, None, {}, live=True); n = len(T); C = [i for i, t in enumerate(T) if t["reading"] == "chain"]; Fl = [i for i, t in enumerate(T) if t["reading"] == "flat"]; U = [i for i, t in enumerate(T) if t["reading"] == "unsupported"]
        flat = [bool(kb.answer(t["q"]) or {}) and mark.right((kb.answer(t["q"]) or {}).get("key", ""), t["key"]) for t in T]; fr = [kb.answer(t["q"]) for t in T]
        gp = {}
        for i in C: kb.byname(T[i]["q"]); gp[i] = gold(kb, T[i], R=readings(kb, T[i]["q"], fr[i]))
        gg = {i: gold(kb, T[i]) for i in C}; ok = lambda r, t: bool(r) and bool(r.get("key")) and mark.right(r["key"], t["key"])
        print(f"{path}: {n} questions: chains {len(C)} (two bonds {sum(len(T[i]['steps']) == 2 for i in C)}, three {sum(len(T[i]['steps']) == 3 for i in C)}), flat {len(Fl)}, unsupported {len(U)}")
        line = lambda name, good, I, facts=None: print(f"  {name:46s} right {sum(good[i] for i in I):4d}/{len(I)}" + (f"; said as a fact {len(facts)}, wrong of them {sum(not good[i] for i in facts)}" if facts is not None else ""))
        full = [x[0] for x in W]; sure = lambda rs, I: [i for i in I if rs[i] and rs[i].get("level") == "sure"]; rs = [x[1] for x in W]
        for name, I in (("the nested questions", C), ("of them two bonds", [i for i in C if len(T[i]["steps"]) == 2]), ("of them three bonds", [i for i in C if len(T[i]["steps"]) == 3])):
            print(name + ":"); line("the flat model as it is", flat, I, sure(fr, I)); line("the stack", full, I, sure(rs, I))
            line("the teacher's plan, the name read by the model", {i: ok(gp[i], T[i]) for i in I}, I); line("the teacher's plan and the teacher's thing", {i: ok(gg[i], T[i]) for i in I}, I)
        ex = [i for i in C if rs[i] and rs[i].get("key") and exact(T[i], rs[i])]; gx = [i for i in C if gg[i].get("key") and exact(T[i], gg[i])]
        print(f"  the very chain meant: the stack {len(ex)}, the teacher's plan and thing {len(gx)}; of those the stack finds {len(set(ex) & set(gx))} ({len(set(ex) & set(gx)) / max(len(gx), 1):.2f})")
        print(f"  right answer by another chain: {sum(full[i] and i not in ex for i in C if rs[i] and rs[i].get('reading') == 'chain')}")
        hq = [i for i in C if T[i].get("hopq")]
        if hq:                                       # the same chain as a talk: each bond asked by a man in its own question, the thing given by the teacher
            def talk(t):
                a = t["anchor"]; r = None
                for qk, (f, v) in zip(t["hopq"], t["steps"]):
                    r = kb.answer(qk, given={"things": [a]}) if a is not None else None; a = v
                return ok(r, t)
            line("asked as a talk, the teacher's things", {i: talk(T[i]) for i in hq}, hq)
        why = collections.Counter()                  # where the stack lost a chain, the first cause
        for i in C:
            if full[i]: continue
            r = rs[i]; t = T[i]; kb.byname(t["q"]); R = readings(kb, t["q"], fr[i]); y = meant(t, R); hops = tuple(f for f, _ in t["steps"])
            why["no plan was laid for the chain meant" if y is None and not any(rr.get("hops") in (hops, hops[:-1]) for rr in R[1:]) else "the name was read as another thing" if y is None else
                "the flat reading was chosen" if not r or r.get("reading") != "chain" else "another plan was chosen" if r["hops"] not in (hops, hops[:-1]) else r["stopped"]["why"] if not r.get("key") and r.get("stopped") else
                "a wrong thing inside the chain" if any(s_["dst"] != v for s_, (f, v) in zip(r["chain"][:-1], t["steps"][:-1])) else "a wrong last value"] += 1
        print("where the stack lost a nested question: " + "; ".join(f"{k} {v}" for k, v in why.most_common()))
        cov = collections.Counter(); miss = collections.Counter()
        for i in C:
            a = T[i]["anchor"]
            for f, v in T[i]["steps"]:
                has_ = bool(bonds(kb, a, f)) if a is not None else False; cov[has_] += 1; miss[f] += not has_; a = v
        print(f"the bonds of the chains meant, looked up one by one with the teacher's thing: the store has {cov[True]} of {cov[True] + cov[False]}; missing most: " + ", ".join(f"{f} {k}" for f, k in miss.most_common(6)))
        print("the flat questions (controls):"); line("the flat model as it is", flat, Fl, sure(fr, Fl)); line("the stack", full, Fl, sure(rs, Fl))
        dec = [i for i in Fl if rs[i] and rs[i].get("reading") == "chain"]; sp = [i for i in Fl if flat[i] and not full[i]]; gn = [i for i in Fl if full[i] and not flat[i]]
        print(f"  read as nested: {len(dec)} of {len(Fl)} ({len(dec) / max(len(Fl), 1):.3f}); right flat and wrong with the stack: {len(sp)} ({len(sp) / max(len(Fl), 1):.3f}); wrong flat and right with the stack: {len(gn)}")
        print(f"the unsupported questions: {len(U)}; the stack answered {sum(bool(rs[i] and rs[i].get('key')) for i in U)}, as a nested chain {sum(bool(rs[i] and rs[i].get('reading') == 'chain' and rs[i].get('key')) for i in U)}, as a nested fact {sum(bool(rs[i] and rs[i].get('reading') == 'chain' and rs[i].get('level') == 'sure') for i in U)}")
        nf = [i for i in range(n) if rs[i] and rs[i].get("reading") == "chain" and rs[i].get("level") == "sure"]; stopped = [i for i in range(n) if rs[i] and rs[i].get("stopped")]
        print(f"nested answers said as a fact: {len(nf)}, wrong {sum(not full[i] for i in nf)}, the upper bound {upper(sum(not full[i] for i in nf), len(nf)):.3f}; chains that ended honestly with no answer: {len(stopped)}")
        r_ = np.random.default_rng(1); fam = collections.defaultdict(list)
        for i in C: fam[family(T[i])].append(i)
        dif = drawn(list(fam.values()), full, flat, r_) if fam else [0.0] * 2000      # a notebook with no chain: nothing to draw again
        print(f"the gain over flat on the nested questions: {(sum(full[i] for i in C) - sum(flat[i] for i in C)) / max(len(C), 1):+.3f}; by things drawn again 2000 times, 95 of 100: from {dif[50]:+.3f} to {dif[1949]:+.3f}")
        a = sorted(x[3] for x in W); b = sorted(x[4] for x in W); q95 = lambda v: v[int(0.95 * (len(v) - 1))]
        print(f"the time of a whole question: flat the middle one {statistics.median(a):.0f} ms, 95% under {q95(a):.0f} ms; with the stack {statistics.median(b):.0f} ms, 95% under {q95(b):.0f} ms")
        if out:
            with open(out + ".part", "w", encoding="utf-8") as o:
                for i, t in enumerate(T): o.write("\t".join(str(v) for v in (t["q"], t["key"], t["reading"], (fr[i] or {}).get("key", ""), int(flat[i]), (rs[i] or {}).get("key", ""), int(full[i]), (rs[i] or {}).get("reading", ""), (rs[i] or {}).get("level", ""), ((rs[i] or {}).get("stopped") or {}).get("says", (rs[i] or {}).get("answer", "")))) + "\n")
            os.replace(out + ".part", out)            # the report gets its name when it is whole
    else:
        if len(sys.argv) < 4 or not os.path.isdir(sys.argv[1]) or not os.path.isfile(sys.argv[2]): sys.exit("usage: compose.py data/kb data/tok.json QUESTION ...     the model is not opened")
        kb = KB(*sys.argv[1:3])
        for q in sys.argv[3:]:
            r = answer(kb, q)
            print(f"? {q}\n  " + (common.L.T["do not know"] if not r else common.L.T["do not know: %s"] % r['stopped']['says'] if r.get("stopped") else f"{r['key']}   [{r.get('reading', 'flat')}; {r['level']}]" + (f"\n  {r['answer']}" if r.get("reading") == "chain" else "")))
