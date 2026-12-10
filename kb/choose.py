# choose.py - the graph or the reader, and how sure: the belief in an answer, apart from the belief in a bond.
#
# A question has two answers. The graph says the value of the best path it built (kb/kb.py, learned); the reader says
# the word it likes most in the passages (answer). A bond may be true and still be no answer to the question: the path
# may lead to another thing or another concept. So three things are told apart:
#   the bond is true               kb/belief.py, measured against the cards (kb/graph.py check)
#   the path answers the question  here: P(the answer of the graph is right | the signs of its path)
#   the word of the reader is right  here: P(the answer of the reader is right | the signs of its vote)
# Each of the two is a logistic regression of three signs, fitted on prepared lessons with their keys (kb/mark.py):
#   the graph    the score of the best path; its lead over the best path that says another value; the belief in the bond
#   the reader   its confidence in the first word; its lead over the second; in how many articles the word was seen (log)
# P(right) = 1 / (1 + exp(-(b + w . z))), z the signs brought to mean 0 and deviation 1 on the lessons. The weights are
# found by Newton's method under the prior N(0, 1) on every weight (the intercept is free): the maximum of the
# posterior, one point, no search. A lesson where a side has no answer teaches that side nothing.
#
# The choice: the answer of the side that is likelier right. Its probability goes with the answer ("p"). The level of
# the answer stays the side's own. Measured on 587 fresh questions (results/route.txt): of the 19 answers it promised
# 0.95 or more, 16 were right, so it cannot yet say what is a fact.
# The reader is slow, so the graph answers first and alone when asking the reader is not worth it. From where on that is,
# the lessons say ("first"): of all the bars t, "the graph alone when its probability is t or more", the one that leaves
# the most right answers on the lessons, each judged by the other parts; of equal bars the lowest, the cheapest. The
# reader is also never asked when the graph is likelier than the reader can ever be (the most its regression gives
# over the range of its signs - an exact bound).
#
# The file: data/kb/choice.npz. With no file, or CHOICE=0, the model answers as before: the graph when the path scores
# 0.8 or more, else the reader.
#
# The lessons are those that were poured (kb/pour.py): no file of questions or of signs is read here.
# usage: python3 -I kb/choose.py fit data/kb data/tok.json stage=NAME ...     fits the two regressions on the lessons of the stages, checks them on parts held out, writes choice.npz
#        python3 -I kb/choose.py check data/kb data/tok.json stage=NAME ...   the written choice against the lessons of other stages: an exam
#        python3 kb/choose.py                                           checks the mathematics
import sys, os, math, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
def fit(X, y, prior=1.0):                            # logistic regression: X signs (n, k), y right or wrong -> (mean, deviation, weights, intercept)
    X = np.asarray(X, float); y = np.asarray(y, float); mu = X.mean(0); sd = X.std(0); sd[sd < 1e-9] = 1.0
    Z = np.hstack([np.ones((len(X), 1)), (X - mu) / sd]); w = np.zeros(Z.shape[1]); L = np.eye(Z.shape[1]) * prior; L[0, 0] = 1e-6      # the prior N(0, 1/prior) on the weights; the intercept is all but free
    for _ in range(100):                             # Newton: the posterior is concave, so this comes to its one maximum
        p = 1.0 / (1.0 + np.exp(-Z @ w)); g = Z.T @ (y - p) - L @ w; H = (Z * (p * (1 - p))[:, None]).T @ Z + L; step = np.linalg.solve(H, g); w = w + step
        if np.abs(step).max() < 1e-10: break
    return mu, sd, w[1:], float(w[0])
def prob(m, x):                                      # a fitted side and the signs of an answer -> P(right)
    mu, sd, w, b = m; return float(1.0 / (1.0 + math.exp(-(b + ((np.asarray(x, float) - mu) / sd) @ w))))
def most(m, lo, hi):                                 # the most a side can give when every sign lies between lo and hi: a linear form is greatest at a corner
    mu, sd, w, b = m; x = np.where(w > 0, hi, lo); return prob(m, x)
RLO, RHI = np.array([0.0, 0.0, math.log(2)]), np.array([1.0, 1.0, math.log(11)])     # the range of the reader's signs: a share, a lead, 1 to 10 articles (a word seen in one article is still answered, at the level "none"; the vote counts ten at most)
def said(p): return ("#", p["bond"][0]) if p.get("bond") and p["bond"][0] is not None else ("=", p["key"])
def graph_side(kb, q, given=None):                   # the answer of the graph, whatever its path scored -> (answer, signs) or None; given: the working state (kb/session.py)
    r = kb.answer(q, floor=-1.0, given=given)
    if not r or not r.get("bond"): return None
    top = kb._best; other = max((p["v"] for p in kb._paths if said(p) != said(top)), default=0.0)
    return r, [top["v"], top["v"] - other, r["conf"]]
def reader_side(kb, q, given=None):                  # the answer of the reader -> (answer, signs) or None
    r = kb.answer(q, floor=float("inf"), given=given)
    return (r, [r["conf"], r["conf"] - r["next"], math.log(1 + min(r["articles"], 10))]) if r else None
class Choice:
    def __init__(s, f): z = np.load(whole(f)); s.g = (z["gmu"], z["gsd"], z["gw"], float(z["gb"])); s.r = (z["rmu"], z["rsd"], z["rw"], float(z["rb"])); s.first = min(most(s.r, RLO, RHI), float(z["first"]))
    def pick(s, kb, q, given=None):                  # -> the answer of the likelier side, with its probability and its level
        G = graph_side(kb, q, given); pg = prob(s.g, G[1]) if G else 0.0
        R = reader_side(kb, q, given) if pg < s.first else None; pr = prob(s.r, R[1]) if R else 0.0
        if not G and not R: return None
        r, p = (G[0], pg) if pg >= pr else (R[0], pr); r = dict(r); r["p"] = p      # the level stays the side's own: a bond is a fact by its witnesses (kb/graph.py), a word by its votes
        r["sides"] = {"graph": (G[0]["key"], pg) if G else None, "reader": (R[0]["key"], pr) if R else None}      # both sides, to be looked at
        return r
def load(d):
    f = os.path.join(d, "choice.npz"); return Choice(f) if os.path.exists(f) and os.environ.get("CHOICE") != "0" else None
def beside(how, f): return os.path.join(os.path.dirname(f), how + os.path.basename(f))
def whole(*files):                                   # the files of one fit, asked by the one who reads them -> the first of them. A put() that was killed leaves its second names beside them:
    left = [beside(how, f) for f in files for how in (".new.", ".old.", ".none.") if os.path.lexists(beside(how, f))]      # the set may be half new, half old, and is not read (as kb/vec.py does not read its tables)
    if left: sys.exit(f"{', '.join(left)}: a fit is putting its files in place, or was stopped there (kb/choose.py, put): the set may be half new and is not read. Run that fit again: it mends the set first")
    return files[0]
def mend(files):                                     # what a put() that was killed left beside these files is told apart and resolved; nothing is removed before it is known what it is
    there = lambda how: [f for f in files if os.path.lexists(beside(how, f))]
    if there(".new."):                               # a new file never took its place: the set was not whole, so every file goes back to what it was
        for f in there(".old."):                     # a file that is gone since was taken away by who had the right (a pour, of a fit on what it changed): it is not put back
            if os.path.exists(f): os.replace(beside(".old.", f), f)
        for f in there(".none."):                    # nothing was there before: a new file that took the place leaves it
            if os.path.exists(f) and not os.path.lexists(beside(".new.", f)): os.remove(f)
    for how in (".new.", ".old.", ".none."):         # no new file waits: every one took its place, the set is whole. Either way the second names go now
        for f in there(how): os.remove(beside(how, f))
READER = ("mu sd w sure", ""); FACT = "w fmu fsd fw fb"      # the fitted files of a store, by name: the arrays each must hold, and the arrays it may hold too
OWN = {"choice.npz": ("gmu gsd gw gb rmu rsd rw rb first", ""), "reader.npz": READER, "reader-exp.npz": READER, "compose.npz": ("w gate", "fmu fsd fw fb"), "session.npz": (FACT, "")}
def room(f, names):                                  # may a fit put its arrays of these names in the file f -> why not, or None. A file of a store that is no fit of this kind is never replaced:
    if not f.endswith(".npz"): return "the name does not end in .npz"      # the name ends as a fit ends, and what stands there is a fit with the same arrays, or with some of them (a fit with a part that may be missing)
    must, may = (set(x.split()) for x in OWN.get(os.path.basename(f), ("", " ".join(names))))      # a name of OWN is kept for its fit, there or not yet: the one who reads it asks for those arrays. Any other name is free
    if not must <= set(names) <= must | may: return f"the name is kept for a fit of other arrays ({', '.join(sorted(must | may))})"
    if not os.path.lexists(f): return None
    try:
        with np.load(f) as z: had = set(z.files)
    except Exception: return "what stands there is no fit"
    return None if had <= set(names) or set(names) <= had else f"what stands there is another fit ({', '.join(sorted(had))})"
def put(files):                                      # {target: write(path)} -> every file is written whole beside its target, and only then are all put in place, one after another.
    no = [f"{f}: {why}" for f, why in ((f, room(f, w.names)) for f, w in files.items() if hasattr(w, "names")) if why]      # asked before anything is touched
    if no: sys.exit("; ".join(no) + ": nothing is written")
    mend(files); tmp, old, none = ({f: beside(how, f) for f in files} for how in (".new.", ".old.", ".none.")); done = []
    try:                                             # A trainer calls it last, when all is fitted and checked: a fit that fails leaves the old files as they were.
        for f, write in files.items(): write(tmp[f])
        for f in files:                              # The old file stays beside under a second name until every new one is in place: a failure at the second puts the first back.
            if os.path.exists(f): os.link(f, old[f])
            else: open(none[f], "w").close()         # No old file: an empty mark says so, for the put() that comes after a kill (mend)
            os.replace(tmp[f], f); done.append(f)
    except BaseException:
        for f in done: os.replace(old[f], f) if os.path.exists(old[f]) else os.remove(f)
        raise
    finally:
        for t in list(tmp.values()) + list(old.values()) + list(none.values()):
            if os.path.exists(t): os.remove(t)
def npz(**arrays):                                   # a writer for put(): numpy adds ".npz" to a name that has none, so the file is opened here and its name is the one put() gave
    def write(t):
        with open(t, "wb") as o: np.savez(o, **arrays)
    write.names = tuple(arrays); return write
def one(q): return " ".join(q.lower().split())      # a question as one example: its capitals and its spaces do not make another (kb/reader_train.py and kb/exp.py count by it)
def groups(keys, qs=None):                           # what the parts are divided by: two keys are one thing when the measure (kb/mark.py, right) takes a spelling of one for an answer to the other
    import mark                                      # ("Alph" and "Alpha", "100" and "99..101", "A" and "Alpha|A"), and so on along the chain. The spellings of a key are its own ways, of a range its two ends.
    uniq = list(dict.fromkeys(keys)); root = {k: k for k in uniq}      # The bound (BOUND): an answer that no key spells and two keys both take is not looked for. -> the name of the thing of every key: the least key of its chain
    def find(x):
        while root[x] != x: root[x] = root[root[x]]; x = root[x]
        return x
    says = {k: [x.strip() for w in k.split("|") for x in (w.split("..") if mark.kind(w) == "range" else [w])] for k in uniq}
    for i, a in enumerate(uniq):                     # every key against every other: a few hundred lessons, a second
        for b in uniq[:i]:
            if find(a) != find(b) and (any(mark.right(w, b) for w in says[a]) or any(mark.right(w, a) for w in says[b])): root[find(a)] = find(b)
    first = {}
    for k, q in zip(keys, qs or ()):                 # qs: the questions of the keys. Two lessons of one question are one thing whatever their keys: the signs of both come from the same words
        if find(first.setdefault(one(q), k)) != find(k): root[find(k)] = find(first[one(q)])
    name = {}
    for k in sorted(uniq): name.setdefault(find(k), k)
    return [name[find(k)] for k in keys]
BOUND = "two lessons are in one part when they ask one question (its capitals and spaces aside), or a spelling of the key of one (of a range: an end of it) is right by the key of the other (kb/mark.py), and so on along the chain; an answer that no key spells and two keys both take is not looked for"
def named(args): return list(dict.fromkeys(x[6:] for x in args if x.startswith("stage=")))      # the stages a command names: one named twice is one stage, its lessons are counted once
def tables(L, stages):                               # the lessons of an exam -> [(what is reported, its lessons)]: every stage by its name alone, whatever the name is; then all together, when there are several
    return [(f"the stage {f}", [x for x in L if x["file"] == f]) for f in stages] + ([(f"the {len(stages)} stages together", L)] if len(stages) > 1 else [])
def signs(d, tokp, stages):                          # the lessons of these stages that were poured (kb/pour.py) -> a line a question: both sides with their signs and whether each is right, and the model as it is
    os.environ["LIVE"] = "1"; os.environ["CHOICE"] = "0"
    from kb import KB
    import mark
    kb = KB(d, tokp); out = []; none = [f for f in stages if not kb.graph().execute("select 1 from told where stage = ? and right is not null limit 1", (f,)).fetchone()]
    if none or not stages: sys.exit(f"{d}: no lesson with a key of the stage {', '.join(none) or '(none was named)'} was poured: nothing is fitted or written")      # one stage named wrongly among several is an error, not a smaller fit
    for f in stages:
        for q, key in kb.graph().execute("select q, right from told where stage = ? and right is not null order by rowid", (f,)).fetchall():
            G = graph_side(kb, q); R = reader_side(kb, q); r = kb.answer(q); side = lambda S: (S[0]["key"], int(mark.right(S[0]["key"], key)), [float(x) for x in S[1]], S[0]["level"]) if S else None
            out.append({"file": f, "q": q, "key": key, "g": side(G), "r": side(R), "now": (r["key"], int(mark.right(r["key"], key)), r["level"]) if r else ("", 0, "none")})
    for x, t in zip(out, groups([x["key"] for x in out], [x["q"] for x in out])): x["thing"] = t
    return out
def models(L):
    g = [x["g"] for x in L if x["g"]]; r = [x["r"] for x in L if x["r"]]
    if not g or not r: sys.exit(f"too few lessons: of {len(L)} the graph answered {len(g)} and the reader {len(r)}, a side has nothing to be fitted on; nothing is written")
    return fit([x[2] for x in g], [x[1] for x in g]), fit([x[2] for x in r], [x[1] for x in r])
def decide(mg, mr, x, first=2.0):                    # a line -> (right, probability, the graph alone, P of the graph, the graph right, the level) of the chosen side: what pick gives
    pg = prob(mg, x["g"][2]) if x["g"] else 0.0; pr = prob(mr, x["r"][2]) if x["r"] else 0.0; gr = x["g"][1] if x["g"] else 0
    if not x["g"] and not x["r"]: return 0, 0.0, False, pg, gr, "none"
    return (gr, pg, pg >= first, pg, gr, x["g"][3]) if pg >= pr or pg >= first else (x["r"][1], pr, False, pg, gr, x["r"][3])
def bar(D):                                          # the decisions of the lessons, made with no bar -> the bar that leaves the most right answers, the lowest of such
    best = (sum(d[0] for d in D), 2.0)
    for t in sorted({d[3] for d in D if d[3] > 0}, reverse=True):
        n = sum(d[4] if d[3] >= t else d[0] for d in D)
        if n >= best[0]: best = (n, t)
    return best[1]
def report(name, L, D):                              # the lines and the decisions made for them -> the table
    n = len(L); now = sum(x["now"][1] for x in L); new = sum(d[0] for d in D); back = sum(d[0] and not x["now"][1] for x, d in zip(L, D)); gone = sum(x["now"][1] and not d[0] for x, d in zip(L, D))
    P = np.clip(np.array([d[1] for d in D]), 1e-6, 1 - 1e-6); Y = np.array([d[0] for d in D], float)
    print(f"{name}: {n} questions. Right: as the model is {now}, by the choice {new} (returned {back}, spoiled {gone}). The graph alone, the reader not asked: {sum(d[2] for d in D)}, right of them {sum(d[0] for d in D if d[2])}.")
    print(f"  the probability of the chosen answer: logarithmic score {float(-(Y * np.log(P) + (1 - Y) * np.log(1 - P)).mean()):.4f}, Brier {float(((P - Y) ** 2).mean()):.4f}; promised {P.mean():.3f}, right {Y.mean():.3f}")
    for lo, hi in ((0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 0.95), (0.95, 1.01)):
        m = (P >= lo) & (P < hi)
        if m.sum(): print(f"      said at {lo:.2f} - {min(hi, 1.0):.2f}: {int(m.sum()):4d} answers, right {Y[m].mean():.3f}, promised {P[m].mean():.3f}")
    sure0 = [x for x in L if x["now"][2] == "sure"]; sure1 = [d for d in D if d[5] == "sure"]      # as pick says it: by the level of the chosen side, not by its probability
    print(f"  said as a fact: as the model is {len(sure0)}, wrong {sum(not x['now'][1] for x in sure0)}; by the choice {len(sure1)}, wrong {sum(not d[0] for d in sure1)}")
def part(thing, k=5): return int(hashlib.sha1(thing.encode()).hexdigest(), 16) % k      # the lessons of one thing (groups) stay in one part: a question said in other words is not judged by a regression that saw it, within the bound said there
def tell(m, names): mu, sd, w, b = m; return f"intercept {b:+.3f}; " + "; ".join(f"{n} {x:+.3f} (mean {u:.3f}, deviation {s_:.3f})" for n, x, u, s_ in zip(names, w, mu, sd))
GN, RN = ("the score of the path", "its lead", "the belief in the bond"), ("the confidence", "its lead", "log(1 + articles)")
def check():
    r = np.random.default_rng(3); X = r.normal(size=(4000, 3)); t = 0.4 + X @ np.array([1.5, -0.7, 0.0]); y = (r.random(4000) < 1 / (1 + np.exp(-t))).astype(float)
    mu, sd, w, b = fit(X, y, prior=1e-9); assert abs(b - 0.4) < 0.12 and np.abs(w / sd - np.array([1.5, -0.7, 0.0])).max() < 0.15, (b, w / sd)      # it finds the weights the data were made with
    m = fit(X, y); p = np.array([prob(m, x) for x in X]); assert abs(p.mean() - y.mean()) < 5e-3                                             # a fitted regression promises, on its lessons, as often as it is right
    g = lambda m_: sum(np.log(prob(m_, x)) if t_ else np.log(1 - prob(m_, x)) for x, t_ in zip(X[:300], y[:300])) - 0.5 * (m_[2] ** 2).sum()
    m3 = fit(X[:300], y[:300]); assert all(g(m3) >= g((m3[0], m3[1], m3[2] + e, m3[3] + d)) - 1e-9 for e, d in ((0.01, 0), (-0.01, 0), (0, 0.01), (0, -0.01)))   # Newton stops at the maximum of the posterior
    assert abs(most(m, np.full(3, -1.0), np.full(3, 1.0)) - max(prob(m, x) for x in np.array(np.meshgrid(*[[-1, 1]] * 3)).T.reshape(-1, 3))) < 1e-12           # the most over a box is at a corner
    one = fit(np.ones((50, 3)), np.r_[np.ones(40), np.zeros(10)]); assert abs(prob(one, [1, 1, 1]) - 0.8) < 1e-3                                         # signs that tell nothing give the share of the right answers
    g = groups(["Alpha|b", "b | alpha", "Gamma", "alpha", "1000", "001000", " 1000 | 1000", "100", "5..09", "05..9", "1.5", "1,50", "15", "-12", "12", "2 | 1,5"])     # two keys the measure takes for one answer go to one part:
    assert g[0] == g[1] == g[3] != g[2] and g[4] == g[5] == g[6] != g[7] and g[8] == g[9] and g[10] == g[11] == g[15] != g[12] and g[13] != g[14] and len(set(g)) == 9     # a name in any capitals, a number by its value with its sign and fraction
    g = groups(["Alph", "Alpha", "100", "99..101", "Delta", "5..9", "9..12", "13..20", "Zed|Alp", "Delta Epsilon", "Eps"]); assert g[0] == g[1] == g[8] and g[2] == g[3] and g[5] == g[6] != g[7] and g[4] == g[9] == g[10] and len(set(g)) == 5      # a spelling of one key that the other takes: a name cut shorter, a number inside a range, ranges that share a number; along the chain
    assert groups(["b", "a", "b"]) == ["b", "a", "b"] and groups(["Alpha", "Alph"]) == groups(["Alph", "Alpha"])[::-1] and part("Alph") == part(groups(["Alpha", "Alph"])[0])      # the name of a thing does not hang on the order of the lessons
    g = groups(["Rome", "Roma", "Oslo", "Bern"], ["Which city?", " which  CITY? ", "And which?", "which city?"]); assert g[0] == g[1] == g[3] != g[2] and groups(["Rome", "Roma"]) == ["Rome", "Roma"] and part(g[0]) == part(g[1])      # one question with two keys, or three, is one thing and stands in one part
    L = {"g": ("a", 1, [1, 1, 1], "doubt"), "r": ("b", 0, [1, 1, 1], "sure")}; hi = (np.zeros(3), np.ones(3), np.zeros(3), 3.0); lo = (np.zeros(3), np.ones(3), np.zeros(3), -3.0)
    assert decide(hi, lo, L)[5] == "doubt" and decide(lo, hi, L)[5] == "sure" and decide(hi, lo, {"g": None, "r": None})[5] == "none"                       # a fact is counted by the level of the side chosen, however likely
    T = tables([{"file": "all"}, {"file": "b"}, {"file": "b"}], named(["stage=all", "stage=b", "stage=all"])); assert [(n, len(M)) for n, M in T] == [("the stage all", 1), ("the stage b", 2), ("the 2 stages together", 3)]      # a stage named twice is counted once; a stage named "all" is a stage
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        a, b = os.path.join(t, "a.npz"), os.path.join(t, "b.txt"); w = lambda v: lambda f: open(f, "w").write(v); put({a: w("1"), b: w("1")})
        def fail(f): raise ValueError("stopped")
        try: put({a: w("2"), b: fail}); assert False
        except ValueError: assert open(a).read() == open(b).read() == "1" and sorted(os.listdir(t)) == ["a.npz", "b.txt"]                                 # a fit that fails in the middle leaves every old file, and nothing beside them
        put({a: w("2"), b: w("2")}); assert open(a).read() == open(b).read() == "2" and sorted(os.listdir(t)) == ["a.npz", "b.txt"]
        real = os.replace; n = [0]
        def second(x, y):                            # the second new file cannot be put in place
            new = os.path.basename(x).startswith(".new."); n[0] += new
            if new and n[0] == 2: raise OSError("stopped")
            return real(x, y)
        os.replace = second
        try: put({a: w("3"), b: w("3")}); assert False
        except OSError: n[0] = 0; assert open(a).read() == open(b).read() == "2" and sorted(os.listdir(t)) == ["a.npz", "b.txt"]                          # the first, already in place, is put back: the set is never mixed
        finally: os.replace = real
        c = os.path.join(t, "c.txt"); os.replace = second
        try: put({c: w("3"), b: w("3")}); assert False
        except OSError: assert open(b).read() == "2" and sorted(os.listdir(t)) == ["a.npz", "b.txt"]                                                      # a file that was not there before is not left there
        finally: os.replace = real
        left = lambda **k: [open(os.path.join(t, name.replace("_", ".")), "w").write(v) for name, v in k.items()]; now = lambda: {x: open(os.path.join(t, x)).read() for x in sorted(os.listdir(t))}
        left(a_npz="3", _old_a_npz="2", _new_b_txt="3"); mend([a, b]); assert now() == {"a.npz": "2", "b.txt": "2"}                                       # killed after the first of two took its place: the first goes back, the set is the old one
        left(a_npz="3", b_txt="3", _old_b_txt="2"); mend([a, b]); assert now() == {"a.npz": "3", "b.txt": "3"}                                             # killed while the second names were removed: the set is the new one, whole
        left(_new_a_npz="4"); mend([a, b]); assert now() == {"a.npz": "3", "b.txt": "3"}                                                                   # killed while it wrote: nothing took a place
        left(c_txt="1", _none_c_txt="", _new_b_txt="4"); mend([c, b]); assert now() == {"a.npz": "3", "b.txt": "3"}                                        # killed after a file that was not there before took its place: it leaves
        left(a_npz="5", _old_a_npz="3", _new_b_txt="5"); put({a: w("6"), b: w("6")}); assert now() == {"a.npz": "6", "b.txt": "6"}                         # a put after a kill mends first, and does not fail on the names that were left
        def refused(*f):
            try: whole(*f); return False
            except SystemExit: return True
        assert whole(a, b) == a; left(_new_b_txt="7"); assert refused(a, b) and refused(b) and whole(a) == a; mend([a, b]); assert whole(b, a) == b; left(_old_a_npz="6"); assert refused(a); mend([a])      # a set with a second name beside one of its files is not read, till it is mended
        left(b_txt="6", _old_b_txt="5", _new_a_npz="7"); os.remove(b); mend([a, b]); assert now() == {"a.npz": "6"}; left(b_txt="6")                           # a file taken away after the kill (a pour, of a fit on what it changed) is not put back
        left(_old_a_npz="5", _old_b_txt="5", _new_b_txt="7"); os.remove(a); os.remove(b); mend([a, b]); assert now() == {}                                    # the whole set taken away: there is nothing to restore, the second names go
        r = os.path.join(t, "r.npz"); put({r: npz(x=np.arange(3))}); assert sorted(os.listdir(t)) == ["r.npz"] and np.load(r)["x"].tolist() == [0, 1, 2]      # numpy adds no ".npz" of its own to the second name
        def kept(f, text, **arrays):                 # a file that is no fit of the arrays is not replaced, and nothing is left beside it
            if text is not None: open(f, "w").write(text)
            try: put({f: npz(**arrays)}); return False
            except SystemExit: return (text is None or open(f).read() == text) and not [x for x in os.listdir(t) if x.startswith(".")]
        assert kept(os.path.join(t, "w.sqlite"), "a book", x=np.arange(3)) and kept(os.path.join(t, "book.npz"), "a book", x=np.arange(3)) and kept(r, None, mu=np.zeros(2)) and kept(os.path.join(t, "none"), None, x=np.arange(3))
        put({r: npz(x=np.arange(2), y=np.arange(2))}); put({r: npz(x=np.arange(4))}); assert np.load(r)["x"].tolist() == [0, 1, 2, 3] and room(os.path.join(t, "new.npz"), ("x",)) is None      # a fit of the same kind, with or without its part that may be missing, is replaced; a new name is free
        free = lambda name, arrays: room(os.path.join(t, name), arrays.split()) is None; rd = "mu sd w sure"      # a name kept for a fit takes the arrays of that fit alone, also where no file stands yet
        assert not free("choice.npz", rd) and not free("session.npz", rd) and not free("compose.npz", FACT) and not free("reader.npz", "mu sd w") and not free("reader-exp.npz", OWN["choice.npz"][0])
        assert free("reader.npz", rd) and free("reader-exp.npz", rd) and free("choice.npz", OWN["choice.npz"][0]) and free("session.npz", FACT) and free("compose.npz", "w gate") and free("compose.npz", FACT + " gate") and free("reader-b.npz", rd)
    print("choose: the mathematics holds")
if __name__ == "__main__":
    a = sys.argv[1:]; stages = named(a[3:])
    if not a: check(); sys.exit()
    if a[0] not in ("fit", "check") or not stages or "" in stages or not all(x.startswith("stage=") for x in a[3:]): sys.exit("usage: choose.py fit|check data/kb data/tok.json stage=NAME ...     no argument: the mathematics is checked")
    d, tokp = a[1:3]; none = [x for x in (d, tokp) + ((os.path.join(d, "choice.npz"),) if a[0] == "check" else ()) if not os.path.exists(x)]
    if none: sys.exit(f"{a[0]}: not there: {', '.join(none)}; the model is not opened, nothing is written")      # all is checked before the model opens
    if a[0] == "fit":
        L = signs(d, tokp, stages); D = [None] * len(L); print(f"  the parts: {len({x['thing'] for x in L})} things in {len(L)} lessons; {BOUND}")
        for k in range(5):                           # every lesson is judged by regressions that did not see the lessons with its right answer
            mg, mr = models([x for x in L if part(x["thing"]) != k])
            for i, x in enumerate(L):
                if part(x["thing"]) == k: D[i] = decide(mg, mr, x)
        first = bar(D); mg, mr = models(L); report("the lessons, each judged by the other four parts, the reader always asked", L, D)
        print(f"  the graph answers alone from {first:.3f}:"); D2 = [None] * len(L)
        for k in range(5):
            m = models([x for x in L if part(x["thing"]) != k])
            for i, x in enumerate(L):
                if part(x["thing"]) == k: D2[i] = decide(m[0], m[1], x, first)
        report("the lessons, each judged by the other four parts, the graph first (the bar was chosen on these same answers: not a fresh measure of it)", L, D2)
        print("  the graph:  " + tell(mg, GN)); print("  the reader: " + tell(mr, RN)); print(f"  the most the reader can give: {most(mr, RLO, RHI):.3f}")
        put({os.path.join(d, "choice.npz"): npz(gmu=mg[0], gsd=mg[1], gw=mg[2], gb=mg[3], rmu=mr[0], rsd=mr[1], rw=mr[2], rb=mr[3], first=first)}); print(f"  written: {os.path.join(d, 'choice.npz')}")
    else:
        C = Choice(os.path.join(d, "choice.npz")); L = signs(d, tokp, stages)
        for name, M in tables(L, stages): report(name, M, [decide(C.g, C.r, x, C.first) for x in M])
