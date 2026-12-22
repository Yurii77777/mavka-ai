# session.py - the working state: what was spoken of a turn ago, and how the next question leans on it.
#
# A question may lean on the question before it: "Коли народився Тарас Шевченко?" - "А де він помер?" - "А там скільки
# людей живе?" - "А Леся Українка?". One answer is not enough to answer the next one: the model must hold what the turn
# left. It holds a frame for each of the last three turns (DEPTH):
#   subject   the thing the question was about (the source of the bond that was asked)
#   concept   the bond that was asked
#   answer    the thing the bond led to. When the bond leads to a word and not to a thing ("засновник: Ілон Маск"), the
#             thing people mean by that word most (the book of names): then the frame holds it less firmly
# A frame holds numbers of things, not words: the graph found them, and a name read again could mean a namesake.
# On the dialogs of the teacher one frame was not enough: in 19 turns of 195 the thing meant stood two turns back.
#
# The next question is read in every way it may lean on the frame, and alone:
#   alone              it says its thing and its concept itself
#   thing              its thing is the subject of the frame, its concept is in its own words     "А де він помер?"
#   answer             its thing is the answer of the frame                                       "А там скільки людей живе?"
#   concept            it names a new thing, its concept is the concept of the frame              "А Леся Українка?"
#   answer+concept     the answer of the frame, the concept of the frame                          "А його?" after "Хто батько ...?"
#   thing+concept      a thing of an earlier frame, the concept of the last one                   "А він?" after "А де вона народилася?"
# A new thing named in few words ("А «Let It Be»?") may be any of its namesakes: all of them are given, and the one that
# has the bond of the frame answers.
# Each reading is a query to the graph (kb/kb.py, learned with "given"): the question is not written again in other words.
#
# Which reading is meant is learned, not declared. A reading has signs:
#   what kind it is; the score of the path the graph built for it; whether a name of a thing was read in the question;
#   or only a title of an article; how many turns back its frame is; how firmly the frame holds the thing;
#   whether the forms of the language in the question ("він", "її", "там": the teacher marked them, kb/typed.py, a form)
#   agree with how its thing is pointed at (the teacher said that too: a referent), or disagree; how sure the frame is.
# The model does not know a word of the language: it compares the marks.
# P(reading) = exp(w . x) / the sum of that over the readings of the question: a conditional logit. The weights are found
# by Newton's method under the prior N(0, 1) on every weight, on dialogs the teacher prepared and marked (stage
# "dialog-fit"): the maximum of the posterior, one point.
#
# Whether a thing can have what is asked at all is learned from the store, not declared: of the things of each kind the
# teacher named (a referent: person, place, work, body), what share has each concept (kinds(), kinds.json). The words of
# the question name a concept whatever the thing is (kb/kb.py, asked): "дружина" is asked of people, not of rivers.
#
# Asking back is one more reading, with signs of its own: the best thing of the frames that the forms do not refuse and
# whose kind has what is asked, and the second best (two things fit alike); a form points back and no frame is there, or no thing of the
# frames agrees with the forms, or more than one does; no name was read; no reading has a strong path. The teacher marked
# the turns where a man would ask back (the key "?"): they are lessons like the others. No margin is declared.
#
# An answer read through the state is said as a fact only when the reading is sure too. How sure: a logistic regression,
# P(the fact is right | the probability of the reading, its lead, the path, how sure the frame is and the reading that
# left it, ...). Its lessons are the model's own walks: the dialogs are cut in five parts, each part is walked with its
# own answers by weights fitted on the other four, so no dialog is judged by weights that saw it. A fact is said when
# that is FACT (0.9, declared: nine of ten) or more. Both stages of dialogs ("dialog-fit", "dialog-dev") are lessons.
#
# A time said before ("тоді"): a frame holds the year its turn answered with, and a form the teacher marked as pointing
# at a time is resolved to the year of the nearest frame that has one. That is all the store allows: its bonds carry no
# time, so what was true in that year cannot be answered. The model says so ({"cannot": "time", "time": the year})
# and does not guess. Resolving the time and answering by it are two abilities; only the first is here.
#
# Many users. The state is of one talk: every user has a Session of their own, and so a stack of their own (the stack
# of a nested question lives in one call, kb/compose.py). The model itself is one and is not made for two questions at
# once (it keeps the reading of the question it is answering on itself, and its books are opened by one thread): a Hub
# owns the model in one thread and answers the questions in the order they come; a user sees only their own frames.
# What a talk left can be taken out and put back (Session.state, restore): it is numbers of things and names of bonds.
#
# The file: data/kb/session.npz. Dialogs are never fed to experience (kb/exp.py): a form read wrongly says nothing
# against a bond.
#
# usage: python3 -I kb/session.py fit data/kb data/tok.json                    fits the readings on the dialogs poured, writes session.npz
#        python3 -I kb/session.py exam data/kb data/tok.json NOTEBOOK [out=turns.tsv]   an exam of dialogs (kb/mark.py dialogs() describes the notebook)
#        python3 -I kb/session.py data/kb data/tok.json "question" "question" ...       a dialog, turn by turn
#        python3 kb/session.py                                                 checks the mathematics
import sys, os, json, time, collections, statistics, sqlite3, threading, queue, copy
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import turn
from typed import IS
from working import Question
os.environ.setdefault("LIVE", "1")
Frame = collections.namedtuple("Frame", "subject concept answer level firm p time", defaults=(1.0, None)); DEPTH = 3      # p: how sure the reading was that left the frame       # firm: 1 - the answer is a thing the bond led to; 0.5 - a thing read from the word of the answer
FACT = 0.9
RANK = {"sure": 1.0, "doubt": 0.5, "none": 0.0}
SIGNS = ("alone", "alone: a name was read", "alone: the score of the path", "alone: a form points back", "thing", "answer", "concept", "answer+concept", "thing+concept",
         "the score of the path", "the forms agree", "the forms disagree", "a form points back", "a name was read", "the frame is sure",
         "turns further back", "the thing is held less firmly", "the new thing is only a title",
         "ask back", "ask back: a form points back", "ask back: no name was read", "ask back: no frame", "ask back: the best path of any reading",
         "ask back: a form points back and no thing agrees", "ask back: more than one thing agrees", "ask back: a form points back and no thing that agrees has a path",
         "the kind of the thing has what is asked", "the words name a concept", "ask back: the best thing that fits", "ask back: the second thing that fits",
         "concept: the words ask something themselves", "alone: the words ask something themselves")
N = {n: i for i, n in enumerate(SIGNS)}
def fit(E, prior=1.0):                               # E: [(the signs of the readings (k, d), which reading is right)] -> the weights of the conditional logit
    d = E[0][0].shape[1]; w = np.zeros(d)
    for _ in range(100):                             # Newton: the posterior is concave, so this comes to its one maximum
        g = -prior * w; H = prior * np.eye(d)
        for X, y in E:
            z = X @ w; p = np.exp(z - z.max()); p /= p.sum(); g += X[y] - p @ X; H += X.T @ (np.diag(p) - np.outer(p, p)) @ X
        step = np.linalg.solve(H, g); w = w + step
        if np.abs(step).max() < 1e-10: break
    return w
def probs(w, X): z = X @ w; p = np.exp(z - z.max()); return p / p.sum()
def suits(reading, ref):                             # a reading of a form and a referent -> True (they agree), False (they do not), None (not known)
    use, target, g, n = reading; kinds, rg, rn = ref if ref else ("", "", "")
    if target == "time": return False                # a thing is not a time
    known = []
    if target == "place" and kinds: known.append("place" in kinds.split(","))
    if g and rg: known.append(bool(set(g) & set(rg)))
    if n and rn: known.append(bool(set(n.split(",")) & set(rn.split(","))))
    return all(known) if known else None
def agreement(kb, back, a):                          # the forms of the question that point back, and a thing -> (they agree, they disagree)
    ref = kb.referent(a); ok = bad = 0
    for rd in back:
        v = [suits(x, ref) for x in rd]
        if any(x is True for x in v): ok += 1
        elif v and all(x is False for x in v): bad += 1
    return float(ok > 0 and bad == 0), float(bad > 0)
def FITS(d): return [os.path.join(d, n) for n in ("session.npz", "kinds.json", "session-facts.tsv")]      # the three files of one fit, put in place together (fit) and read as one set
class Alone:                                         # a question answered with no state, and what its reading left behind
    def __init__(s, kb, q, nested=True):
        import choose
        s.r = kb.answer(q); s.named = getattr(kb, "_named", None); s.title = next(iter(getattr(kb, "_wide", ())), None); s.cands = list(dict.fromkeys(list(getattr(kb, "_cands", None) or [])[:8] + list(getattr(kb, "_wide", ()))[:8] + loose(kb, q))); s.back = [[x for x in rd if x[0] != "ask"] for _, rd in kb.forms(q)]; s.back = [b for b in s.back if b]
        s.context = {"named": s.named}
        G = choose.graph_side(kb, q); s.v = G[1][0] if G else 0.0      # the score of its best path, whoever answered
        if nested:                                   # a question that asks of a thing it does not name (kb/compose.py); its stack is in that call
            import compose
            if compose.load(kb) is not None: kb.byname(q); s.r = compose.answer(kb, q, flat=s.r, context=s.context)
class Session:
    def __init__(s, kb, rule=None, concepts=None, reader=None, weights=None, investigator=None):   # rule "thing": no fitted weights - the thing before is carried whenever the question names none (a control of the exam)
        import choose, own, talk                     # concepts: what the teacher declared for the facts of a talk (kb/own.py, declared()); without them a talk takes no claim
        s.investigator = investigator; s.explanation = None
        s.concepts = concepts or {}; s.own = own.Own(s.concepts, s.known); s.last = None      # reader: the teacher's reader of a user's words (lang/uk/utter.py): read(text) -> readings, say(concept, value, way) -> words;
        s.reader = reader; s.weights = weights; s.talk = talk.Talk(s.own, me=getattr(reader, "me", talk.ME), w=weights)          # weights: the fitted weights of its marks (data/kb/talk.json; the tool that fits them is kept outside the project). The core knows no word of the language: the reader is given to it
        s.kb = kb; s.frames = []; s.rule = rule; s.memo = None; s.choice = choose.load(kb.d); f, k, ff = FITS(kb.d); choose.whole(f, k, ff); s.w = None; s.fact = None; s.pask = 0.0; s.kinds = {}
        if os.path.exists(k):
            with open(k, encoding="utf-8") as source: s.kinds = json.load(source)
        # the three files of one fit are read as one set: while a fit that was stopped left a second name beside one of them, none is read (kb/choose.py, whole)
        # memo: a dict - the same question after the same frames is read and answered once (the fit walks the dialogs many times)
        if rule is None and os.path.exists(f): z = np.load(f); s.w = z["w"]; s.fact = (z["fmu"], z["fsd"], z["fw"], float(z["fb"])) if "fw" in z else None
    @property
    def frame(s): return s.frames[0] if s.frames else None
    def keep(s, F): s.frames = [F] + s.frames[:DEPTH - 1]
    def ungrounded(s, q, *, commit):
        """An adapter may recognize a gap before a weak guess leaves any evidence."""
        return None
    def known(s, sid): return s.kb.t.execute("select 1 from art where sid = ?", (sid,)).fetchone() is not None    # is it a thing of the shared store, by its name there?
    def fresh(s):                                    # a talk of another user: the model and what was fitted are shared, what the talk holds is its own
        import own
        import talk
        S = copy.copy(s)
        S.frames = []
        S.last = S.memo = S.explanation = None
        S.own = own.Own(S.concepts, S.known)
        S.talk = talk.Talk(S.own, me=getattr(S.reader, "me", talk.ME), w=S.weights)
        if getattr(getattr(s, "investigator", None), "memory", None) is not None:
            S.investigator = copy.copy(s.investigator)
            S.investigator.memory = None
        return S
    def resume_public(s, text, previous):
        # Only the initial referent is selectable. Neither an intermediate
        # value nor a conflicting claim can be supplied by the user.
        hint = s.reader.fragment(text)
        question = s.talk.question.refine(hint, lambda a: s.reader.description(s.kb.name(a)))
        completing = (not question and (previous or {}).get("status") == "relation"
                      and text.rstrip().endswith("?") and not s.reader.new_subject(text))
        if completing:
            question = s.talk.question
        s.talk.question = question
        if not question:
            return None
        if not question.resolved:
            return {"clarify": True, "key": "", "level": "none", "of": [s.kb.name(a) for a in question.live],
                    "issue": question.issue}
        _, (hops, outer), subject = question.fill(question.live[0])
        if completing:
            outer = text.rstrip()[:-1]
        # Recheck every link. The choice is local intent, never a journal
        # binding between an ambiguous title and one of its namesakes.
        r = s.investigator.run(s.kb, "", subject, hops, outer)
        s.explanation = copy.deepcopy(r.get("research"))
        if s.explanation["status"] == "relation":
            r["clarify"] = True
        if r.get("key"):
            s.keep(left(s.kb, r["thing"], r["concept"], r))
        return r
    def hear(s, text, *, clauses=None):              # an adapter may already have read the clauses while assessing the turn
        if s.investigator and s.investigator.asks_why(text):
            s.talk.question = None
            return {"from": "explanation", "evidence": copy.deepcopy(s.explanation)}
        previous, s.explanation = s.explanation, None
        asks = text.rstrip().endswith("?")
        # A referent is evidence about intent, never a claim by the speaker.
        r = None
        if s.talk.question and s.talk.question.goal[0] == "public":
            continued = s.resume_public(text, previous)
            if continued: return continued
        elif s.talk.question and hasattr(s.reader, "fragment"):
            r = s.talk.resume(s.reader.fragment(text))
        if not r and not asks and s.investigator and s.investigator.memory:
            review = s.investigator.statement(s.kb, text, previous)
            if review:
                s.explanation = copy.deepcopy(review.get("research"))
                s.frames = []
                return review
        checking = asks and s.investigator is not None and s.investigator.memory is not None
        if not r:
            if clauses is None:
                clauses = s.reader.read(text) if s.reader else []
            keep = s.talk.mark() if asks else None
            r = s.talk.hear(clauses, keep)
        did = r["did"]
        if did == "answer":
            by = list(dict.fromkeys([*r.get("refs", ()), *(v["by"] for v in r["values"])]))
            if s.talk.question:
                s.explanation = {"quotes": [s.own.event(i)["record"].get("said") for i in by]}
            return {"key": "; ".join(s.reader.say(r["concept"], v["label"], v["way"]) for v in r["values"]),
                    "level": "sure" if r["sure"] else "doubt", "from": "talk", "of": r["of"],
                    "by": by, "conflict": r["conflict"], "unread": r.get("unread", 0), "unheard": list(s.talk.unheard)}
        if did == "ask back":
            result = {"clarify": True, "key": "", "level": "none", "from": "talk", "of": r["of"]}
            if s.talk.question and s.talk.question.issue:
                result["issue"] = s.talk.question.issue
            return result
        if did in ("told", "noted"): return {"told": r["told"], "unread": r.get("unread", 0), "unheard": list(s.talk.unheard), "from": "talk"}
        if asks and (did == "lost" or r.get("proper")):
            if len(clauses) == 1 and hasattr(s.reader, "needs_speaker"):
                import compose
                rest, titles = compose.QUOTED.subn(" ", clauses[0]["said"])
                if s.reader.needs_speaker(rest, bool(titles)):
                    # An unparsed personal question cannot be answered by a public namesake.
                    s.talk.back(keep)
                    return {"clarify": True, "key": "", "level": "none", "from": "talk"}
            if checking and len(clauses) == 1:
                # Unread words of a public question must not shadow the next pronoun.
                s.talk.back(keep)
                if did == "lost" and s.frame and not s.own.log:
                    got = s.talk.choose(clauses[0])
                    if got and got[0]["act"] == "ask" and got[0]["subject"]["how"] == "pronoun":
                        return s.ask(text, require="referent")
            return s.ask(text)
        if checking and r.get("new") and not r.get("told"):
            # An unbound noun can introduce a chain about a named work.
            # Keep the private reading unless a full public plan is supported.
            choices = [got[0] for c in clauses if (got := s.talk.choose(c))]
            if len(choices) == 1 and choices[0]["act"] == "ask" and not choices[0]["subject"].get("mine"):
                import compose
                if compose.load(s.kb) and any(p.hops for p in compose.plans(s.kb, text)[1]):
                    answer = s.ask(text, require="chain")
                    if answer:
                        s.talk.back(keep)
                        return answer
        if did == "unknown": return {"key": "", "level": "none", "from": "talk"}  # the talk never said this: of a thing it spoke of, or of a thing called by a common word ("де телефон?" is asked of the user's phone, and no store knows it)
        return {"told": 0, "unread": r.get("unread", 1), "from": "talk"}          # a statement that was not read: nothing is kept, and the model says so
    def tell(s, events):
        result = s.own.tell(events)
        if result["taken"] and getattr(s, "talk", None): s.talk.question = None
        s.explanation = None
        return result
    def holds(s, thing, concept): return s.own.holds(thing, concept)
    def state(s):                                    # what the talk left, as plain data: to be kept outside the model and put back. A talk with no facts of its own: the frames alone, as before
        F = [list(F) for F in s.frames]; return {"v": 1, "frames": F, "own": s.own.state(), "talk": s.talk.state()} if s.own.log else F
    def restore(s, st):                              # nothing is changed when the state does not hold
        import own, talk
        new = isinstance(st, dict); O = own.Own(s.concepts, s.known); T = talk.Talk(O, me=getattr(getattr(s, "reader", None), "me", talk.ME), w=getattr(s, "weights", None))
        if new:
            if st.get("v") != 1 or not isinstance(st.get("frames"), list): raise ValueError("not a state of a talk")
            O.restore(st["own"])
            if "talk" in st: T.restore(st["talk"])
        s.frames = [Frame(*F) for F in ((st["frames"] if new else st) or [])[:DEPTH]]; s.own = O; s.talk = T
        s.explanation = None  # source receipts belong only to the current live turn
        return s
    def has(s, a, f):                                # how usual the concept f is for things of the kind of a, against the kind it is most usual for (0..1)
        ref = s.kb.referent(a); row = s.kinds.get(f) if f else None
        return max((row.get(k, 0.0) for k in ((ref[0] if ref else "") or "-").split(",")), default=0.0) if row else 0.0
    def readings(s, q, A, frames=None):                           # -> [{"kind", "things", "concept", "x": the signs, "G": the graph's answer and signs}] ; the first is "alone", the last is "ask back"
        import choose
        if frames is None: frames = s.frames
        kb = s.kb; back = float(bool(A.back)); name = float(A.named is not None); x = np.zeros(len(SIGNS)); x[:4] = 1.0, name, A.v, back
        new = A.named if A.named is not None else A.title; x[N["alone: the words ask something themselves"]] = min(kb.asked(q, new)[1], 1.0) if new is not None else 0.0
        out = [{"kind": "alone", "things": None, "concept": None, "x": x, "G": None}]; seen = set()
        news = list(dict.fromkeys(([new] if new is not None else []) + A.cands)); f0 = frames[0].concept if frames else None
        for j, F in enumerate(frames):             # the nearest frame first: of two frames that give one reading, the nearer gives it
            todo = []
            if F.subject is not None: todo.append(("thing", (F.subject,), None, 1.0))
            if F.answer is not None and F.answer != F.subject: todo.append(("answer", (F.answer,), None, F.firm))
            if news and F.concept and [a for a in news if a != F.subject]: todo.append(("concept", tuple(a for a in news if a != F.subject), F.concept, 1.0))
            if F.answer is not None and F.concept: todo.append(("answer+concept", (F.answer,), F.concept, F.firm))
            if j and f0 and F.subject is not None: todo.append(("thing+concept", (F.subject,), f0, 1.0))
            for kind, things, f, firm in todo:
                if (things, f) in seen: continue
                seen.add((things, f)); G = choose.graph_side(kb, q, {"things": list(things), "concept": f}); x = np.zeros(len(SIGNS)); x[N[kind]] = 1.0
                a = G[0].get("thing", things[0]) if G else things[0]
                x[N["the score of the path"]] = G[1][0] if G else 0.0; x[N["the forms agree"]], x[N["the forms disagree"]] = agreement(kb, A.back, a) if kind != "concept" else (0.0, 0.0)
                x[N["a form points back"]] = back; x[N["a name was read"]] = name if kind != "concept" else 0.0; x[N["the frame is sure"]] = RANK[F.level]
                own = kb.asked(q, a); fq, vq = (f, 1.0) if f else own       # "А Леся Українка?" has no word for what is asked; "Яка довжина Суецького каналу?" has, and leans on nothing
                x[N["concept: the words ask something themselves"]] = min(own[1], 1.0) if kind == "concept" else 0.0; x[N["the kind of the thing has what is asked"]] = s.has(a, fq); x[N["the words name a concept"]] = min(vq, 1.0)
                x[N["turns further back"]] = j; x[N["the thing is held less firmly"]] = 1.0 - firm; x[N["the new thing is only a title"]] = float(kind == "concept" and A.named is None)
                out.append({"kind": kind, "things": list(things), "concept": f, "x": x, "G": G, "fp": F.p})
        x = np.zeros(len(SIGNS)); ag = [r for r in out[1:] if r["x"][N["the forms agree"]]]; fits = {r["things"][0] for r in ag}; path = max([r["x"][N["the score of the path"]] for r in ag], default=0.0)
        x[N["ask back"]:N["ask back"] + 8] = 1.0, back, 1.0 - name, float(not frames), max([A.v] + [r["x"][N["the score of the path"]] for r in out[1:]]), float(back and not fits), float(len(fits) > 1), back * (1.0 - path)
        fit_ = {}                                    # a thing fits when the forms do not refuse it and its kind has what is asked
        for r in out[1:]:
            if r["kind"] != "concept": a = r["things"][0]; fit_[a] = max(fit_.get(a, 0.0), (1.0 - r["x"][N["the forms disagree"]]) * r["x"][N["the kind of the thing has what is asked"]])
        top = sorted(fit_.values(), reverse=True) + [0.0, 0.0]; x[N["ask back: the best thing that fits"]], x[N["ask back: the second thing that fits"]] = top[0], top[1]
        out.append({"kind": "ask back", "things": None, "concept": None, "x": x, "G": None}); return out
    def choose(s, R, A):                             # the readings -> (the one meant, its probability, its lead over the next)
        if s.w is None:
            k = next((i for i, r in enumerate(R) if r["kind"] == "thing"), 0) if s.rule == "thing" and A.named is None else 0; return R[k], 1.0, 1.0
        p = probs(s.w, np.array([r["x"] for r in R])); o = np.argsort(-p); lead = float(p[o[0]] - (p[o[1]] if len(o) > 1 else 0.0))
        s.pask = float(p[-1]) if R[-1]["kind"] == "ask back" else 0.0; return R[o[0]], float(p[o[0]]), lead
    @turn.scoped
    def ask(s, q, A=None, commit=True, *, require=None):              # -> the answer (kb/kb.py), with "reading", "lead"; {"clarify": True, ...} when the model asks back; None - it does not know
        import choose
        if s.investigator and s.investigator.asks_why(q):
            if commit: s.talk.question = None
            return {"from": "explanation", "evidence": copy.deepcopy(s.explanation)}
        if commit:
            previous, s.explanation = s.explanation, None
            if s.talk.question and s.talk.question.goal[0] == "public":
                continued = s.resume_public(q, previous)
                if continued: return continued
            s.talk.question = None
        kb = s.kb; A = A or Alone(kb, q)
        # A complete, self-contained question about a quoted name has no
        # slot for an earlier answer. When checking a possible public chain,
        # compare the standalone reading with clarification on its own terms.
        frames = s.frames
        if require == "chain" and not A.back and A.context.get("complete") and A.context.get("title"):
            frames = ()
        key = (q, tuple(frames)); M = s.memo if s.memo is not None else {}
        when = next((F.time for F in frames if F.time), None) if any(x[1] == "time" for rd in A.back for x in rd) else None
        if when and s.rule is None:                  # the question points at a time said before; the bonds of the store carry no time
            if require == "chain": return None
            return {"cannot": "time", "time": when, "key": "", "level": "none", "reading": "time"}
        R = M[key] if key in M else M.setdefault(key, s.readings(q, A, frames)); s.last = R; best, p, lead = s.choose(R, A)
        if require == "chain" and best["kind"] != "alone": return None
        if best["kind"] == "ask back": return {"clarify": True, "key": "", "level": "none", "reading": "ask back", "lead": lead, "readings": [(r["kind"], r["things"]) for r in R]}
        if best["kind"] == "alone":
            r = A.r
            if r and r.get("clarify"):
                if commit and s.investigator and hasattr(s.reader, "fragment") and A.context.get("choice"):
                    options, hops, plan = A.context["choice"]
                    outer = A.context.get("outer")
                    if outer: hops = (*hops, None)
                    if hops and s.investigator.understood(p, lead, plan):
                        # A class specified by the question applies to every
                        # option, even if only one label repeats it.
                        common = s.reader.description(A.context["cls"])
                        s.talk.question = Question.open(("public", (hops, outer), None), options, common=common)
                return r
            subject = r.get("thing") if r else A.named; concept = (r or {}).get("concept")
        else:
            given = {"things": best["things"], "concept": best["concept"]}
            if "r" not in best: best["r"] = s.choice.pick(kb, q, given) if s.choice and not best["concept"] else (best["G"][0] if best["G"] else None)
            r = best["r"]
            concept = best["concept"] or (r or {}).get("concept"); subject = (r or {}).get("thing", best["things"][0])
        if s.investigator:
            r = s.investigator.review(kb, q, A, best, p, lead, r)
            if r and r.get("research"):
                subject, concept = r["thing"], r["concept"]
        if require == "chain" and not (r and (r.get("chain") or r.get("research"))): return None
        if require == "referent":
            # Compare the same requested relation for every compatible referent.
            # Its affinity for a kind comes from the store, not this subject's edges.
            if (not A.back or not r or best["kind"] not in ("thing", "answer")
                    or not r.get("bond") or kb.asked(q, subject)[0] != r["bond"]):
                return None
            fits = {t["things"][0]: s.has(t["things"][0], r["bond"]) for t in R
                    if t["kind"] in ("thing", "answer") and not t["x"][N["the forms disagree"]]}
            top = max(fits.values(), default=0)
            possible = [a for a in fits if fits[a] == top]
            if len(possible) > 1:
                if (commit and s.investigator and hasattr(s.reader, "description")
                        and all(kb.asked(q, a)[0] == r["bond"] for a in possible)):
                    s.talk.question = Question.open(("public", ((r["bond"],), None), None), possible)
                return {"clarify": True, "key": "", "level": "none", "of": [kb.name(a) for a in possible]}
            if not top or possible != [subject]: return None
        if r is None:
            if commit: s.keep(left(kb, subject, concept, r)._replace(p=p * best.get("fp", 1.0)))
            return None
        r = dict(r); r["reading"] = best["kind"]; r["lead"] = lead; r["pr"] = p
        r["fx"] = [p, lead, float(best["x"][N["the score of the path"]]), float(best["x"][N["the frame is sure"]]), float(best["x"][N["turns further back"]]), float(r.get("p", r.get("conf", 0.0))),
                   float(best["x"][N["the kind of the thing has what is asked"]]), float(best["x"][N["the forms agree"]]), float(best.get("fp", 1.0)),
                   s.pask, float(bool(r.get("bond"))), float(best["kind"] == "thing"), float(best["kind"] == "answer"), float(best["kind"] == "concept"), float(best["x"][N["the words name a concept"]]),
                   float(best["x"][N["a form points back"]]), float(best["x"][N["the forms disagree"]]), float(r.get("kind") in ("year", "num"))]
        if s.fact is not None and best["kind"] != "alone" and r.get("level") == "sure" and choose.prob(s.fact, r["fx"]) < FACT: r["level"] = "doubt"; r["confirmed"] = None     # the bond is sure, the reading is not
        # A retrieved article alone does not identify the requested subject.
        # Resolve competing readings before writing either the journal or the frame.
        if (not require and best["kind"] == "alone" and r.get("key") and r.get("level") != "sure"
                and A.named is None and not A.context.get("complete")):
            gap = s.ungrounded(q, commit=commit)
            if gap is not None:
                if commit: s.frames = []
                return gap
        if commit and s.investigator:
            receipt = s.investigator.commit(kb, q, r, A.context) if s.investigator.memory else s.investigator.receipt(kb, r)
            status = (receipt or {}).get("status")
            if status == "multiple" and (require or r.get("chain") or r.get("research")):
                s.explanation = copy.deepcopy(receipt)
                return {"clarify": True, "key": "", "level": "none", "of": receipt["gap"]["alternatives"]}
            if require and (status != "supported" or require == "chain" and not receipt.get("inference")):
                return None
            if r.get("level") == "sure" and status in ("denied", "multiple", "conflict"):
                r.update(level="doubt", confirmed=None)
            s.explanation = copy.deepcopy(receipt)
        if commit: s.keep(left(kb, subject, concept, r)._replace(p=p * best.get("fp", 1.0)))      # the frame is left after the gate: the next turn leans on what was said, a doubt as a doubt
        return r
def loose(kb, q):                                    # the things a capital word of the question may name, however rarely: the bond of the frame will choose among them
    out = []; nm = kb.names()
    ws = [w for w in __import__("re").findall(r"[\w'’-]+", q)]
    for n in (3, 2, 1):
        for i in range(1, len(ws) - n + 1):
            if ws[i][:1].isupper(): out += [r[0] for r in nm.execute("select art from name where name = ? order by n desc, art limit 5", (" ".join(ws[i:i + n]).lower(),))]
    return out[:10]
def kinds(kb):                                       # {concept: {kind: the share of things of the kind that have it, against the kind that has it most}}; "-" - a thing of no kind said
    K = {a: (k or "-").split(",") for a, k in kb.t.execute("select art, kinds from referent order by art")}; tot = collections.Counter(k for v in K.values() for k in v); cnt = collections.defaultdict(collections.Counter); tot["-"] += kb.c.execute("select count(*) from art").fetchone()[0] - len(K)      # a thing of no referent row is a thing of no kind said: it is counted where its bonds are counted
    for f, a in kb.graph().execute("select distinct concept, src from edge where p >= 0.5 and concept != ?", (IS,)):
        for k in K.get(a, ("-",)): cnt[f][k] += 1
    out = {}
    for f, c in cnt.items():
        sh = {k: c[k] / tot[k] for k in c if tot[k]}; m = max(sh.values(), default=0.0); out[f] = {k: v / m for k, v in sh.items()} if m else {}
    return out
class Hub:                                           # many users, one model: a thread owns the model, every user has a state of their own
    def __init__(s, make, session=None, most=10000, idle=1800.0, room=32 << 20):    # make() -> the model, called in the thread that will own it; session(model) -> a fresh state
        s.room = room; s.held = 0                    # room: the bytes the facts of all the talks may take together (kb/own.py); over it the talks left alone longest are forgotten
        s.q = queue.Queue(); s.most = most; s.idle = idle; s.users = collections.OrderedDict(); s.ready = threading.Event(); s.err = None; s.lock = threading.Lock(); s.closed = False
        s.t = threading.Thread(target=s.run, args=(make, session or Session), daemon=True); s.t.start(); s.ready.wait()
        if s.err: raise s.err
    def run(s, make, session):
        kb = None
        try: kb = make(); first = session(kb)
        except BaseException as e:
            s.err = e
            try:
                if hasattr(kb, "close"): kb.close()
            finally: s.ready.set()
            return
        agent = getattr(first, "investigator", None)
        persistent = hasattr(agent, "bind")
        s.ready.set()
        rests, rested = getattr(first, "rests", None), False        # a state with a lasting memory works on it while nobody talks
        while True:
            try: job = s.q.get(timeout=rests) if rests and not rested else s.q.get()
            except queue.Empty:
                rested = True
                try: first.rest()
                except Exception as e: sys.stderr.write(f"rest: {e}\n")
                continue
            rested = False
            if job is None:
                if persistent: agent.close()
                if hasattr(first, "close"): first.close()        # what the first state opened beside the model: the notebook of a lasting memory
                if hasattr(kb, "close"): kb.close()
                return
            user, what, arg, done = job; now = time.monotonic()
            def before(S, line):                     # what the agent of the sources does ahead of a turn
                if persistent and S.investigator.before_turn(kb, line):
                    S.explanation = None
                    S.frames = []
                    if S.talk.question and S.talk.question.goal[0] == "public":
                        S.talk.question = None
            try:
                size = lambda S: getattr(S, "b", getattr(getattr(S, "own", None), "b", 0))
                drop = lambda u: setattr(s, "held", s.held - size(s.users.pop(u)[0]))
                for u in [u for u, (_, at) in s.users.items() if now - at > s.idle]: drop(u)             # a talk left alone is forgotten
                if what == "replay" and user in s.users: drop(user)
                present = user in s.users
                if present:
                    S = s.users[user][0]
                else:
                    S = first.fresh()
                    if hasattr(S, "bind") and what != "replay": S.bind(user)          # a state that keeps something of its user between talks (teacher/playroom.py)
                    if persistent: S.investigator = agent.bind(user)
                was = size(S) if present else 0
                if what not in ("forget", "replay"): before(S, arg if what == "hear" else None)
                if what == "ask": done["r"] = S.ask(arg)
                elif what == "hear": done["r"] = S.hear(arg)
                elif what == "tell": done["r"] = S.tell(arg)
                elif what == "holds": done["r"] = S.holds(*arg)
                elif what == "state": done["r"] = S.state()
                elif what == "restore": S.restore(arg)
                elif what == "replay":               # the talk is these lines: its scene is made anew, and the lasting memory neither hears them again nor loses anything
                    if persistent: S.investigator.memory.forget()
                    for line in arg:
                        before(S, line); S.hear(line)
                    if hasattr(S, "bind"): S.bind(user)
                    if hasattr(S, "settle"): S.settle()
                elif what == "knowledge": done["r"] = S.investigator.memory.inspect() if persistent else None
                elif what == "rest": done["r"] = first.rest() if rests else None     # the work of a quiet hour, done now
                elif what == "forget":
                    if persistent: S.investigator.memory.forget()
                    if getattr(S, "memory", None) is not None and type(user) is not tuple: S.memory.forget()     # the end of one talk is not the wish of the person to be forgotten
                    if present: drop(user)
                else: raise ValueError("unknown conversation operation")
                # Admit a new conversation only after a successful turn or
                # restore. An absent owner's read, forget or failed restore
                # must never evict a different conversation.
                if what != "forget" and (present or what in ("ask", "hear", "tell", "restore", "replay")):
                    s.users[user] = (S, time.monotonic())
                    s.users.move_to_end(user)
                    s.held += size(S) - was
                    while len(s.users) > s.most or (s.held > s.room and len(s.users) > 1):
                        drop(next(iter(s.users)))
            except BaseException as e: done["e"] = e
            done["ok"].set()
    def call(s, user, what, arg=None, *, session_id=None):
        # The caller supplies authenticated ids. A pair cannot collide with any
        # legacy scalar id. Check before looking in the LRU (True == 1 in Python).
        if type(user) not in (str, int) or session_id is not None and type(session_id) not in (str, int):
            raise TypeError("user and session ids must be strings or integers")
        if session_id is not None:
            user = (user, session_id)
            if what == "restore":
                if (type(arg) is not dict or "state" not in arg
                        or arg.get("scope") != list(user)
                        or any(type(v) not in (str, int) for v in arg["scope"])):
                    raise ValueError("state belongs to a different conversation")
                arg = arg["state"]
        done = {"ok": threading.Event()}
        with s.lock:                                 # a job is never put behind the word to stop: nobody would answer it
            if s.closed: raise RuntimeError("the hub is closed: nothing answers")
            s.q.put((user, what, arg, done))
        done["ok"].wait()
        if "e" in done: raise done["e"]
        if session_id is not None and what == "state":
            return {"scope": list(user), "state": done["r"]}
        return done.get("r")
    def ask(s, user, q, *, session_id=None): return s.call(user, "ask", q, session_id=session_id)
    def hear(s, user, text, *, session_id=None): return s.call(user, "hear", text, session_id=session_id)
    def tell(s, user, events, *, session_id=None): return s.call(user, "tell", events, session_id=session_id)
    def holds(s, user, thing, concept, *, session_id=None): return s.call(user, "holds", (thing, concept), session_id=session_id)
    def state(s, user, *, session_id=None): return s.call(user, "state", session_id=session_id)
    def knowledge(s, user, *, session_id=None): return s.call(user, "knowledge", session_id=session_id)
    def restore(s, user, st, *, session_id=None): return s.call(user, "restore", st, session_id=session_id)
    def replay(s, user, lines, *, session_id=None): return s.call(user, "replay", list(lines), session_id=session_id)   # after a restart: the talk so far, without its last line
    def forget(s, user, *, session_id=None): return s.call(user, "forget", session_id=session_id)
    def rest(s): return s.call("", "rest")           # work on the lasting memory now, between the talks
    def close(s):                                    # the jobs put before are answered, then the thread ends; a call after it fails at once
        with s.lock:
            if not s.closed: s.closed = True; s.q.put(None)
        s.t.join()
# ---- the dialogs of the teacher: fitting and the exam
def by_name(kb, word):                               # the thing people mean by a word, when they mean one thing by it more often than all the others (the book of names)
    if not word: return None
    rows = kb.names().execute("select art, n from name where name = ? order by art", (word.lower(),)).fetchall(); tot = sum(n for _, n in rows)
    top = max(rows, key=lambda r: r[1], default=None); return top[0] if top and tot >= 5 and top[1] * 2 > tot else None
def left(kb, subject, concept, r):                   # what a turn leaves: the frame of its subject, its concept and its answer
    b = (r or {}).get("dst"); firm = 1.0
    shape = kb.concept_types().get(r["bond"]) if r and r.get("bond") else None
    if b is None and r:                              # the answer is a word: a year and a number are no thing; a name is the thing most meant by it
        if not r.get("research") and (shape or r.get("kind")) not in ("year", "num"): b = by_name(kb, r["key"]); firm = 0.5
    y = __import__("re").fullmatch(r"\d{3,4}", str((r or {}).get("key", "")).strip()) if r and (shape == "year" or r.get("kind") == "year") else None
    return Frame(subject, concept, b, (r or {}).get("level", "none"), firm, 1.0, y.group(0) if y else None)
def golden(kb, t, d=(), i=None):                     # a turn the teacher marked -> the frame it leaves when it is understood and answered rightly
    a = t["subject"]; f = t["concept"]; g = kb.graph(); r = None; said = next((u["subject"] for u in d if u["from"][0] == [i, "answer"] and u["subject"] is not None), None)
    if said is not None: return Frame(a, f, said, "sure", 1.0, 1.0, None)      # a later turn leans on the answer of this one: the teacher said which thing it is
    if a is not None and f:
        row = g.execute("select dst, key, val from edge where src = ? and concept = ? and p >= 0.5 order by p desc limit 1", (a, f)).fetchone()
        if row: r = {"dst": row[0], "key": kb.label(row[0]) if row[0] is not None else row[1], "bond": f, "level": "sure"}
    F = left(kb, a, f, r); return F._replace(level="sure")
def meant(t, R):                                     # the reading the teacher marked, among the readings of the question -> its number, or None when no frame gives it
    fs, fc = t["from"]
    if t["key"] == "?": return len(R) - 1 if R[-1]["kind"] == "ask back" else None
    if fs is None or fc is None: return None
    if fs == "current" and fc == "current": return 0
    f = None if fc == "current" else t["concept"]
    return next((j for j, r in enumerate(R) if j and r["things"] and t["subject"] in r["things"] and r["concept"] == f and (r["kind"] == "concept") == (fs == "current")), None)
def poured(kb, stage):                               # the dialogs of a stage, as they were poured -> [[turn, ...]]
    D = collections.OrderedDict()
    for dg, q, key, a, f, fs, fc, full in kb.graph().execute("select dialog, q, key, subject, concept, fsub, fcon, full from dialog where stage = ? order by dialog, turn", (stage,)):
        D.setdefault(dg, []).append({"q": q, "key": key, "subject": a, "concept": f, "from": (json.loads(fs), json.loads(fc)), "full": full})
    return list(D.values())
def origin(x, i, slots):                             # where a slot of the turn i is from, as a notebook says it ("here", "thing 2", "answer 1", "concept 1") -> as the template says it (kb/typed.py, origin)
    import typed                                     # None: the measure does not know it - a word that is no slot of these, no number, or a turn that is not before this one
    if x == "here": return "current"
    p = x.split(); o = [int(p[1]) - 1, {"thing": "subject"}.get(p[0], p[0])] if len(p) == 2 and p[1].isascii() and p[1].isdigit() else None
    return o if o and o[1] in slots and typed.origin(o, i) else None
def turns(path):                                     # a notebook of dialogs (kb/mark.py), read with no model: every origin is one the measure knows, or the reading stops
    import mark
    D = mark.dialogs(path)
    for d in D:
        for i, t in enumerate(d):
            fr = (origin(t["from"][0], i, ("subject", "answer")), origin(t["from"][1], i, ("concept",)))
            if None in fr: sys.exit(f"{path}: the turn {i + 1} «{t['q']}» says its thing is from «{t['from'][0]}» and its concept from «{t['from'][1]}». A thing is from: here, thing N, answer N; a concept: here, concept N; N a turn before this one, counted from 1. The measure knows no other")
            t["from"] = fr
    return D
def notebook(kb, path):                              # a notebook of dialogs -> the same turns as the poured ones; the exam is never poured
    out = []
    for d in turns(path):
        out.append([])
        for t in d:
            r = kb.t.execute("select id from art where title = ?", (t["thing"],)).fetchone() if t["thing"] else None
            out[-1].append({"q": t["q"], "key": t["key"], "subject": r[0] if r else None, "concept": t["concept"] or None, "from": t["from"], "full": t["full"] or None})
    return out
def sort(t):                                         # what a turn leans on, as the teacher marked it
    fs, fc = t["from"]
    if t["key"] == "?": return "asks back"
    if fs is None or fc is None: return "not said"   # a turn poured with no "from" (the template lets it): it is counted, and teaches no reading (meant())
    if fs == "current": return "alone" if fc == "current" else "concept"
    return ("thing" if fs[1] == "subject" else "answer") + ("" if fc == "current" else "+concept")
def examples(kb, D, K=None):                         # the dialogs, walked with the frames the teacher marked -> the lessons of the conditional logit: (signs, the reading meant, the dialog)
    E = []; lost = 0; S = Session(kb, rule="none")   # K: the table of kinds (kinds()), when it is not yet written
    if K is not None: S.kinds = K
    for di, d in enumerate(D):
        S.frames = []
        for i, t in enumerate(d):
            A = Alone(kb, t["q"]); R = S.readings(t["q"], A); y = meant(t, R)
            if y is None: lost += 1
            else: E.append((np.array([r["x"] for r in R]), y, di))
            S.keep(golden(kb, t, d, i))
    return E, lost
def walk(kb, D, S, gold=False, memo=None):      # the dialogs, walked by a session -> a line a turn: (right, the answer or None, the turn, the time)
    import mark
    out = []; memo = memo if memo is not None else {}
    for d in D:
        S.frames = []
        for i, t in enumerate(d):
            A = memo.get(t["q"]) or memo.setdefault(t["q"], Alone(kb, t["q"])); t0 = time.perf_counter(); r = S.ask(t["q"], A); ms = (time.perf_counter() - t0) * 1000
            ask = bool(r and r.get("clarify")); ok = ask if t["key"] == "?" else bool(r) and not ask and mark.right(r["key"], t["key"])
            out.append((ok, r, t, ms, S.frame, meant(t, S.last) is not None if getattr(S, "last", None) and not ask else None))
            if gold: S.frames = S.frames[1:]; S.keep(golden(kb, t, d, i))
    return out
def check():
    r = np.random.default_rng(5); w0 = np.array([1.2, -0.8, 0.5]); E = []
    for _ in range(3000):
        X = r.normal(size=(4, 3)); p = probs(w0, X); E.append((X, int(r.choice(4, p=p))))
    w = fit(E, prior=1e-9); assert np.abs(w - w0).max() < 0.12, w                                                   # it finds the weights the choices were made with
    w = fit(E[:200]); g = lambda v: sum(np.log(probs(v, X)[y]) for X, y in E[:200]) - 0.5 * (v ** 2).sum()
    assert all(g(w) >= g(w + e) - 1e-9 for e in 0.01 * np.vstack([np.eye(3), -np.eye(3)]))                         # Newton stops at the maximum of the posterior
    same = [(np.ones((3, 3)), 0)] * 10; assert np.allclose(probs(fit(same), np.ones((3, 3))), 1 / 3)                # signs that tell nothing choose nothing
    she = ("argument", "entity", "f", "sg"); there = ("reference", "place", "", ""); then = ("reference", "time", "", "")
    assert suits(she, ("person", "f", "sg")) is True and suits(she, ("person", "m", "sg")) is False and suits(she, ("person", "", "")) is None and suits(she, None) is None
    assert suits(there, ("place", "f", "sg")) is True and suits(there, ("person", "m", "sg")) is False and suits(there, ("", "f", "sg")) is None and suits(then, ("place", "", "")) is False
    T = lambda a, f, fs, fc, key="x": {"q": "", "key": key, "subject": a, "concept": f, "from": (fs, fc)}; rd = lambda k, a, f: {"kind": k, "things": [a] if a else None, "concept": f}
    R = [rd("alone", None, None), rd("thing", 1, None), rd("answer", 2, None), rd("concept", 3, "автор"), rd("answer+concept", 2, "автор"), rd("thing", 7, None)]
    assert meant(T(1, "жанр", [0, "subject"], "current"), R) == 1 and meant(T(2, "жанр", [0, "answer"], "current"), R) == 2 and meant(T(3, "автор", "current", [0, "concept"]), R) == 3
    assert meant(T(2, "автор", [0, "answer"], [0, "concept"]), R) == 4 and meant(T(3, "жанр", "current", "current"), R) == 0 and meant(T(9, "жанр", [0, "subject"], "current"), R) is None
    assert meant(T(1, "жанр", [0, "subject"], "current", "?"), R) is None and meant(T(1, "жанр", [0, "subject"], "current", "?"), R + [rd("ask back", None, None)]) == 6 and meant(T(3, "жанр", "current", [0, "concept"]), R) is None and meant(T(7, "жанр", [0, "subject"], "current"), R) == 5
    assert sort(T(1, "x", None, None)) == "not said" and sort(T(1, "x", "current", [0, "concept"])) == "concept"         # a turn with no "from" is sorted, not an error
    th = ("subject", "answer"); assert origin("here", 0, th) == "current" and origin("thing 1", 1, th) == [0, "subject"] and origin("answer 2", 2, th) == [1, "answer"] and origin("concept 1", 1, ("concept",)) == [0, "concept"]
    assert all(origin(x, 1, th) is None for x in ("thing", "thing 2", "thing 0", "thing x", "concept 1", "there 1", "thing 1 2", "")) and origin("answer 1", 1, ("concept",)) is None      # an origin the measure does not know is refused, not raised on
    import tempfile
    with tempfile.TemporaryDirectory() as t_:
        def reads(text):
            open(t_ + "/n.tsv", "w", encoding="utf-8").write(text)
            try: return turns(t_ + "/n.tsv")
            except SystemExit: return None
        assert reads("q\tk\t\t\t\t\t\n")[0][0]["from"] == ("current", "current") and reads("q\tk\t\t\t\t\t\nq\tk\tt\tc\tanswer 1\tconcept 1\t\n")[0][1]["from"] == ([0, "answer"], [0, "concept"])
        assert reads("q\tk\tt\tc\tthing\t\t\n") is None and reads("q\tk\tt\tc\tthing 1\t\t\n") is None and reads("q\tk\t\t\t\t\t\nq\tk\tt\tc\tconcept 1\t\t\n") is None      # a notebook with such an origin is refused before a model is there
    class Fake:                                      # many users at once: each sees their own talk, in their own order, and the model is touched by one thread
        def __init__(s, kb): s.kb = kb; s.frames = []
        def ask(s, q): s.kb["threads"].add(threading.get_ident()); time.sleep(0.0005 * (hash(q) % 3)); s.frames = s.frames + [q]; return list(s.frames)
        def state(s): return list(s.frames)
        def restore(s, st): s.frames = list(st); return s
        def fresh(s): return Fake(s.kb)
    kb = {"threads": set()}; H = Hub(lambda: kb, Fake, most=50); got = {}
    def user(u): got[u] = [H.ask(u, f"{u}/{i}") for i in range(20)]
    T = [threading.Thread(target=user, args=(u,)) for u in range(16)]; [t.start() for t in T]; [t.join() for t in T]
    assert all(got[u][i] == [f"{u}/{k}" for k in range(i + 1)] for u in range(16) for i in range(20)) and len(kb["threads"]) == 1 and threading.get_ident() not in kb["threads"]
    st = H.state(3); H.forget(3); assert H.state(3) == [] and H.restore(3, st) is None and H.ask(3, "x")[-2:] == ["3/19", "x"]
    try: Hub(lambda: sys.exit("no store")); assert False
    except SystemExit: pass                                                                                          # a model that cannot be made does not leave the caller waiting
    for u in range(100, 160): H.ask(u, "q")
    assert len(H.users) == 50 and 0 not in H.users and 159 in H.users; H.close()                                     # the oldest talks are forgotten when there are too many
    def after():
        try: H.ask(1, "x"); late.append("answered")
        except RuntimeError: late.append("refused")
    late = []; t = threading.Thread(target=after, daemon=True); t.start(); t.join(5); assert late == ["refused"]; H.close()      # a call after the hub was closed fails at once and does not wait for ever; closing twice is nothing
    import own, typed
    class NoKB: c = sqlite3.connect(":memory:"); d = "/nonexistent"
    NoKB.t = NoKB.c; NoKB.c.execute("create table art(sid text)"); NoKB.c.execute("insert into art values ('w:1')")
    C = own.declared([{"type": "concept", "concept": "місце", "kind": "name", "changes": True}]); ev = lambda i, r: json.loads(typed.event(i, "talk", r))
    turn = lambda place: [ev("k", {"type": "thing", "thing": "own:key", "title": "ключ"}), ev("1", {"type": "claim", "thing": "own:key", "concept": "місце", "value": place, "key": "k", "witness": "user", "stage": "talk"})]
    F = Frame(1, "автор", 2, "sure", 1.0, 0.9, "1814"); S = Session.__new__(Session); S.kb = NoKB; S.concepts = C; S.own = own.Own(C, S.known); S.frames = [F]; S.weights = None; S.reader = None
    N = lambda: S.fresh(); assert N().restore(json.loads(json.dumps(S.state()))).frames == [F] and S.state() == [list(F)]           # a talk with no facts of its own: the state of the old shape, and it is still taken
    A = N(); B = N(); assert A.tell(turn({"thing": "w:1"})) == {"taken": True} and A.tell(turn({"thing": "w:2"}))["refused"] == "1" and B.holds("own:key", "місце")["status"] == "unknown" and B.own.log == [] and S.own.log == []      # every talk has its own
    A.frames = [F]; st = json.loads(json.dumps(A.state())); R = N().restore(st); assert st["v"] == 1 and R.frames == [F] and R.holds("own:key", "місце") == A.holds("own:key", "місце") == {"status": "known", "values": [{"value": {"thing": "w:1"}, "by": "1"}]}
    bad = dict(st, own={"v": 1, "events": st["own"]["events"][1:]})
    try: R.restore(bad); assert False
    except ValueError: assert R.frames == [F] and R.holds("own:key", "місце")["status"] == "known"                                  # a state that does not hold changes nothing
    R.restore([]); assert R.frames == [] and R.own.log == []
    class Talk(Fake):                                # the hub gives every user a talk of their own, and keeps its facts apart
        def __init__(s, kb): Fake.__init__(s, kb); s.own = own.Own(C, {"w:1"}.__contains__)
        def fresh(s): return Talk(s.kb)
        tell = Session.tell; holds = Session.holds
    H = Hub(lambda: kb, Talk); assert H.tell("a", turn({"thing": "w:1"})) == {"taken": True} and H.tell("b", turn({"text": "стіл"})) == {"taken": True}
    assert H.holds("a", "own:key", "місце")["values"][0]["value"] == {"thing": "w:1"} and H.holds("b", "own:key", "місце")["values"][0]["value"] == {"text": "стіл"} and H.holds("c", "own:key", "місце")["status"] == "unknown"
    one = H.users["b"][0].own.b; assert H.held == H.users["a"][0].own.b + one and H.forget("a") is None and H.held == one; H.close()
    H = Hub(lambda: kb, Talk, room=3 * one); [H.tell(u, turn({"text": "стіл"})) for u in "abcde"]                    # the facts of all the talks have a bound together: the talks left alone longest go
    assert list(H.users) == ["c", "d", "e"] and H.held == 3 * one and H.holds("a", "own:key", "місце")["status"] == "unknown" and H.holds("e", "own:key", "місце")["status"] == "known"; H.close()
    with tempfile.TemporaryDirectory() as t_:        # the files of a fit that was stopped half in place are not read
        K_ = type("K", (), {"d": t_}); assert Session(K_).kinds == {}; open(os.path.join(t_, ".old.session-facts.tsv"), "w").close()
        try: Session(K_); assert False
        except SystemExit: pass
    print("session: the mathematics holds")
def table(name, W, later=True):                      # the lines of a walk -> one line of the report
    L = [x for x in W if x[2]["i"]] if later else W; fact = [x for x in L if x[1] and x[1].get("level") == "sure"]
    return f"  {name:34s} right {sum(x[0] for x in L):4d}/{len(L)}; said as a fact {len(fact)}, wrong of them {sum(not x[0] for x in fact)}"
if __name__ == "__main__":
    if len(sys.argv) < 2: check(); sys.exit()
    from kb import KB
    import mark
    cmd = sys.argv[1]
    if cmd == "fit":
        if len(sys.argv) != 4 or not os.path.isdir(sys.argv[2]) or not os.path.isfile(sys.argv[3]): sys.exit("usage: session.py fit data/kb data/tok.json     the model is not opened, nothing is written")      # the arguments first
        kb = KB(*sys.argv[2:4]); f, fk, ff = FITS(kb.d); K = json.loads(json.dumps(kinds(kb), ensure_ascii=False)); kb._kinds = K      # nothing is deleted or written till all is fitted: the table of kinds is held here (kb/compose.py reads kb._kinds)
        import choose
        choose.mend([f, fk, ff])                     # but what a fit that was killed left half in place is put right first, as put() would: the set is read below, and a half set is not read
        D = poured(kb, "dialog-fit") + poured(kb, "dialog-dev"); E3, lost = examples(kb, D, K); E = [(X, y) for X, y, _ in E3]
        if len({di % 5 for _, _, di in E3}) < 2: sys.exit(f"the stages dialog-fit and dialog-dev gave {len(D)} dialogs and {len(E)} lessons, in fewer than two parts: nothing to fit, session.npz and kinds.json are left as they are")
        w = fit(E); hit = sum(int(np.argmax(probs(w, X))) == y for X, y in E)
        print(f"the dialogs: {len(D)}, turns {sum(len(d) for d in D)}; lessons {len(E)}; no frame could give the reading meant: {lost}")
        P = 0; W0 = []; S = Session(kb, rule="none"); S.kinds = K; S.memo = {}; memo = {}
        for k in range(5):                           # every dialog judged, and walked with its own answers, by weights fitted on the other four parts
            wk = fit([(X, y) for X, y, di in E3 if di % 5 != k]); P += sum(int(np.argmax(probs(wk, X))) == y for X, y, di in E3 if di % 5 == k)
            S.w = wk; W0 += walk(kb, [d for di, d in enumerate(D) if di % 5 == k], S, memo=memo)
        print(f"  the reading meant is chosen: on the lessons themselves {hit}/{len(E)}; each dialog judged by the other four parts {P}/{len(E)}")
        bs = collections.Counter(); br = collections.Counter()
        for x in W0: bs[sort(x[2])] += 1; br[sort(x[2])] += x[0]
        print("  walked with its own answers, right by what the turn leans on: " + "; ".join(f"{k} {br[k]}/{bs[k]}" for k in sorted(bs)))
        for n, x in zip(SIGNS, w): print(f"    {x:+.3f}  {n}")
        L = [(x[1]["fx"], x[0]) for x in W0 if x[1] and x[1].get("level") == "sure" and x[1].get("reading") != "alone"]      # facts read through the state, the model's own frames
        if not L: sys.exit("no fact was read through the state: nothing to fit the belief in such a fact on; session.npz and kinds.json are left as they are")
        m = choose.fit([a for a, _ in L], [float(y) for _, y in L]); kept = [y for a, y in L if choose.prob(m, a) >= FACT]
        for b in (0.5, 0.6, 0.7, 0.8, 0.9): k = [y for a, y in L if choose.prob(m, a) >= b]; print(f"    P >= {b}: {len(k)} facts, wrong {sum(not y for y in k)}")
        def tokinds(t):
            with open(t, "w", encoding="utf-8") as o: json.dump(K, o, ensure_ascii=False)
        def tofacts(t):
            with open(t, "w", encoding="utf-8") as o:
                for x in W0:
                    if x[1] and "fx" in x[1]: o.write("\t".join([str(int(x[0])), x[1].get("level", ""), x[1].get("reading", ""), sort(x[2])] + [f"{v:.4f}" for v in x[1]["fx"]]) + "\n")
        choose.put({fk: tokinds, ff: tofacts, f: choose.npz(w=w, fmu=m[0], fsd=m[1], fw=m[2], fb=m[3])})      # the three files of one fit, put in place together
        ab = [x for x in W0 if x[1] and x[1].get("clarify")]
        print(f"  walked with its own answers by the other four parts: turns {len(W0)}, right {sum(x[0] for x in W0)}; asked back {len(ab)}, rightly {sum(x[0] for x in ab)}, of {sum(x[2]['key'] == '?' for x in W0)}")
        print(f"    facts read through the state {len(L)}, wrong of them {sum(not y for _, y in L)}; said as a fact when the reading is sure too (P >= {FACT}): {len(kept)}, wrong of them {sum(not y for y in kept)}"); print(f"  written: {f}")
    elif cmd == "exam":
        if len(sys.argv) < 5: sys.exit("exam: a store, a tokenizer and a notebook are needed, then maybe out=FILE")
        path = sys.argv[4]; out = next((a[4:] for a in sys.argv[5:] if a.startswith("out=")), None); none = [x for x in sys.argv[2:5] if not os.path.exists(x)] + ([os.path.dirname(os.path.abspath(out))] if out and not os.path.isdir(os.path.dirname(os.path.abspath(out))) else [])
        if none: sys.exit(f"exam: not there: {', '.join(none)}; the model is not opened, nothing is written")      # all is checked before the model opens
        no = mark.apart(out, [sys.argv[3], path], [sys.argv[2]]) if out else None      # the report is not written over the notebook, the tokenizer or a file of the store (kb/mark.py)
        if no: sys.exit(f"exam: {no}: the model is not opened, nothing is written")
        if not turns(path): sys.exit(f"exam: {path} holds no question: the model is not opened, nothing is written")      # and an origin the measure does not know stops it here
        kb = KB(*sys.argv[2:4]); D = notebook(kb, path); memo = {}
        for d in D:
            for i, t in enumerate(d): t["i"] = i; t["sort"] = sort(t)
        S = Session(kb); W = walk(kb, D, S, memo=memo); G = walk(kb, D, Session(kb), gold=True, memo=memo); C = walk(kb, D, Session(kb, rule="thing"), memo=memo)
        N = [(bool(memo[t["q"]].r) and t["key"] != "?" and mark.right(memo[t["q"]].r["key"], t["key"]), memo[t["q"]].r, t, 0.0, None) for d in D for t in d]      # no state at all
        Fu = []                                      # the question in full, as a man would ask it with no dialog: what the model can answer when nothing must be carried
        for d in D:
            for t in d:
                r = kb.answer(t["full"]) if t["full"] else None; Fu.append((bool(r) and t["key"] != "?" and mark.right(r["key"], t["key"]), r, t, 0.0, None))
        n = len(W); later = [x for x in W if x[2]["i"]]
        print(f"{path}: {len(D)} dialogs, {n} turns, {len(later)} of them after the first")
        print("the turns after the first:"); print(table("the working state", W)); print(table("no state (every question alone)", N)); print(table("the thing before, always", C))
        print(table("the frames of the teacher", G)); print(table("the questions written in full", Fu))
        print("the first turns:"); print(table("the working state", [x for x in W if not x[2]["i"]], later=False))
        print("by what the turn leans on (right: the working state / no state / the questions in full; of):")
        for k in ("thing", "answer", "concept", "thing+concept", "answer+concept", "alone", "asks back"):
            I = [i for i, x in enumerate(W) if x[2]["i"] and x[2]["sort"] == k]
            if I: print(f"    {k:16s} {sum(W[i][0] for i in I):4d} / {sum(N[i][0] for i in I):4d} / {sum(Fu[i][0] for i in I):4d}   of {len(I)}")
        # was the question understood: the thing and the concept the answer was read from, against the marks of the teacher
        und = [x for x in later if x[2]["key"] != "?"]; sub = sum(x[4].subject == x[2]["subject"] for x in und); con = sum(x[4].concept == x[2]["concept"] for x in und)
        print(f"the reading: the thing is the one meant {sub}/{len(und)}; the concept {con}/{len(und)}; both {sum(x[4].subject == x[2]['subject'] and x[4].concept == x[2]['concept'] for x in und)}/{len(und)}")
        got = [x for x in und if x[5] is not None]; print(f"  the reading meant was among the readings the frames gave: {sum(x[5] for x in got)}/{len(got)} (the rest is a lost thing, not a wrong choice); right when it was there {sum(x[0] for x in got if x[5])}, when it was not {sum(x[0] for x in got if not x[5])}")
        print("by how deep the turn is (right / of): " + "; ".join(f"turn {k + 1}: {sum(x[0] for x in W if x[2]['i'] == k)}/{sum(1 for x in W if x[2]['i'] == k)}" for k in range(1, 5) if any(x[2]["i"] == k for x in W)))
        tm = [x for x in W if x[1] and x[1].get("cannot")]; print(f"a time said before was pointed at: {len(tm)} turns; resolved to a year and not answered (the store has no time in its bonds): {len(tm)}")
        al = [i for i, x in enumerate(W) if x[2]["i"] and x[2]["sort"] == "alone"]; carried = [i for i in al if W[i][1] is not None and W[i][1].get("reading") != "alone"]
        print(f"a question that stood alone, {len(al)}: read as leaning on the state {len(carried)}; right with no state and wrong with it {sum(N[i][0] and not W[i][0] for i in al)}")
        asked = [x for x in later if x[1] and x[1].get("clarify")]; print(f"asked back: {len(asked)}, rightly {sum(x[0] for x in asked)}; turns where asking back was right: {sum(x[2]['key'] == '?' for x in later)}")
        I = [i for i, x in enumerate(W) if x[2]["i"]]; print(f"turn by turn, the state against no state: right only with the state {sum(W[i][0] and not N[i][0] for i in I)}, right only with no state {sum(N[i][0] and not W[i][0] for i in I)}")
        ms = sorted(x[3] for x in later); print(f"the time of a turn after the first (the readings and the answer, the question alone already answered): " + (f"the middle one {statistics.median(ms):.0f} ms, 95% under {ms[int(0.95 * (len(ms) - 1))]:.0f} ms" if ms else "no dialog has a second turn, nothing was timed"))
        r = np.random.default_rng(1)
        starts = np.cumsum([0] + [len(d) for d in D]); dif = []; bad = []; rt = []
        for _ in range(2000):                        # whole dialogs drawn again: how far the gain over no state may be chance
            pick = r.integers(0, len(D), len(D)); I = [i for k in pick for i in range(starts[k] + 1, starts[k + 1])]; dif.append(sum(W[i][0] for i in I) - sum(N[i][0] for i in I))
            fc = [i for i in I if W[i][1] and W[i][1].get("level") == "sure"]; bad.append(sum(not W[i][0] for i in fc) / max(len(fc), 1)); rt.append(sum(W[i][0] for i in I) / max(len(I), 1))
        dif.sort(); bad.sort(); rt.sort(); print(f"by dialogs drawn again 2000 times (95 of 100): the gain over no state from {dif[50]} to {dif[1949]} turns; right from {rt[50]:.3f} to {rt[1949]:.3f}; wrong among the facts from {bad[50]:.3f} to {bad[1949]:.3f}")
        if out:
            with open(out + ".part", "w", encoding="utf-8") as o:
                for x, y in zip(W, N): o.write("\t".join(str(v) for v in (x[2]["q"], x[2]["key"], x[2]["sort"], (x[1] or {}).get("key", ""), int(x[0]), (x[1] or {}).get("reading", ""), (x[1] or {}).get("level", ""), (y[1] or {}).get("key", ""), int(y[0]))) + "\n")
            os.replace(out + ".part", out)            # the report gets its name when it is whole
    elif cmd == "users":                             # many users at once on the living model: every talk must come out as it does alone
        a = sys.argv[2:4]; n = int(sys.argv[5]) if len(sys.argv) > 5 else 12; D = [[t["q"] for t in d] for d in mark.dialogs(sys.argv[4])][:n]
        if not D: sys.exit(f"users: the first {n} dialogs of {sys.argv[4]} are no dialog at all: there is no user to ask, the model is not opened")
        if len(sys.argv) > 6:                        # nested questions too (kb/mark.py nested()): each user asks two between the turns of their talk, and a turn after leans on what the chain left
            C = [t["q"] for t in mark.nested(sys.argv[6]) if t["kind"] == "chain"]
            if len(C) < 2 * len(D): sys.exit(f"users: {sys.argv[6]} holds {len(C)} questions of the reading chain, and {len(D)} users ask two each ({2 * len(D)}): the model is not opened")
            D = [d[:1] + [C[2 * u]] + d[1:] + [C[2 * u + 1]] for u, d in enumerate(D)]
        kb = KB(*a); one = []; key = lambda r: None if not r else (r.get("key"), "chain" if r.get("hops") is not None else r.get("reading"), (r.get("stopped") or {}).get("says"))
        for d in D:
            S = Session(kb); one.append([key(S.ask(q)) for q in d])
        H = Hub(lambda: KB(*a)); many = {}
        def user(u): many[u] = [key(H.ask(u, q)) for q in D[u]]
        T = [threading.Thread(target=user, args=(u,)) for u in range(len(D))]; t0 = time.perf_counter(); [t.start() for t in T]; [t.join() for t in T]; dt = time.perf_counter() - t0
        st = [H.state(u) for u in range(len(D))]; H.close(); same = sum(many[u] == one[u] for u in range(len(D))); nq = sum(len(d) for d in D); nest = sum(1 for u in many for k in many[u] if k and k[1] == "chain")
        print(f"{len(D)} users at once, {nq} questions in {dt:.1f} s ({1000 * dt / nq:.0f} ms a question), {nest} of them read as nested: the talks that came out as they do alone: {same}/{len(D)}; states kept apart: {len({json.dumps(x) for x in st})} different of {len(st)}")
        if same != len(D): sys.exit(1)
        # the hardest crossing: the talks are dealt out turn by turn, one question of every user in a row, so that every question of a user comes right after a question of another;
        # then a state is taken out, the hub is closed, a new hub is opened, the state is put back, and the talk goes on
        H = Hub(lambda: KB(*a)); deal = {u: [] for u in range(len(D))}; half = {u: len(D[u]) // 2 for u in deal}
        for k in range(max(len(d) for d in D)):
            for u in deal:
                if k < half[u]: deal[u].append(key(H.ask(u, D[u][k])))
        st = {u: json.loads(json.dumps(H.state(u))) for u in deal}; H.close(); H = Hub(lambda: KB(*a))
        for u in deal: H.restore(u, st[u])
        for k in range(max(len(d) for d in D)):
            for u in reversed(list(deal)):
                if half[u] <= k < len(D[u]): deal[u].append(key(H.ask(u, D[u][k])))
        H.close(); same2 = sum(deal[u] == one[u] for u in deal); lean = sum(1 for u in deal for x in one[u] if x and x[1] not in ("alone", "chain", None))
        print(f"dealt out turn by turn, the states taken out and put back into a new hub in the middle: the talks that came out as they do alone: {same2}/{len(D)}; turns that leaned on the state of their own user: {lean}")
        if same2 != len(D): sys.exit(1)
    else:
        if len(sys.argv) < 4 or not os.path.isdir(sys.argv[1]) or not os.path.isfile(sys.argv[2]): sys.exit("usage: session.py data/kb data/tok.json QUESTION ...     the model is not opened")
        kb = KB(*sys.argv[1:3]); S = Session(kb)
        for q in sys.argv[3:]:
            r = S.ask(q); F = S.frame
            print(f"? {q}\n  " + (common.L.T["ask back"] if r and r.get("clarify") else common.L.T["then is %s"] % r['time'] if r and r.get("cannot") else common.L.T["do not know"] if not r else f"{r['key']}   [{r['reading']}; {r['level']}]") + (f"\n  about: {kb.name(F.subject) if F.subject is not None else '-'}; asked: {F.concept or '-'}; led to: {kb.name(F.answer) if F.answer is not None else '-'}" if F else ""))
