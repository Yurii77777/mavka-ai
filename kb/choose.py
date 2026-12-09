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
    def __init__(s, f): z = np.load(f); s.g = (z["gmu"], z["gsd"], z["gw"], float(z["gb"])); s.r = (z["rmu"], z["rsd"], z["rw"], float(z["rb"])); s.first = min(most(s.r, RLO, RHI), float(z["first"]))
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
def mend(files):                                     # what a put() that was killed left beside these files is told apart and resolved; nothing is removed before it is known what it is
    there = lambda how: [f for f in files if os.path.lexists(beside(how, f))]
    if there(".new."):                               # a new file never took its place: the set was not whole, so every file goes back to what it was
        for f in there(".old."): os.replace(beside(".old.", f), f)
        for f in there(".none."):                    # nothing was there before: a new file that took the place leaves it
            if os.path.exists(f) and not os.path.lexists(beside(".new.", f)): os.remove(f)
    for how in (".new.", ".old.", ".none."):         # no new file waits: every one took its place, the set is whole. Either way the second names go now
        for f in there(how): os.remove(beside(how, f))
def put(files):                                      # {target: write(path)} -> every file is written whole beside its target, and only then are all put in place, one after another.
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
    return write
def ways(key):                                       # the ways of a key as the measure sees them (kb/mark.py), each once: a number as its value ("001000" is 1000, "1,50" is 1.5),
    import mark                                      # a range as its two ends, a name in the spelling the measure does not tell apart
    way = lambda w: str(mark.val(w)) if mark.kind(w) == "number" else "..".join(str(int(x)) for x in w.strip().split("..")) if mark.kind(w) == "range" else " ".join(mark.words(w))
    return sorted({way(w) for w in key.split("|")})
def thing(key): return "|".join(ways(key))           # the right answer of one key
def groups(keys):                                    # what the parts are divided by: keys that share a way accept a common answer and are one thing, and so on along the chain
    root = {}                                        # ("A" and "Alpha|A", then "Alpha|B"): -> the name of the thing of every key, the ways of its whole chain
    def find(x):
        while root.setdefault(x, x) != x: root[x] = root[root[x]]; x = root[x]
        return x
    W = [ways(k) for k in keys]; all_ = {}
    for ws in W:
        for w in ws: root[find(w)] = find(ws[0])
    for w in sorted(root): all_.setdefault(find(w), []).append(w)
    return ["|".join(all_[find(ws[0])]) for ws in W]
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
    for x, t in zip(out, groups([x["key"] for x in out])): x["thing"] = t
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
def part(thing, k=5): return int(hashlib.sha1(thing.encode()).hexdigest(), 16) % k      # the lessons with one right answer (groups) stay in one part: a question said in other words is never judged by a regression that saw it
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
    assert thing("Alpha|b") == thing("b | alpha") != thing("beta") and part(thing("Alpha")) == part(thing("alpha"))                                         # two keys the measure takes for one answer go to one part
    assert thing("1000") == thing("001000") == thing(" 1000 | 1000") != thing("100") and thing("5..09") == thing("05..9") and thing("a|a|b") == thing("b|a")     # a number by its value, a way said twice once
    assert thing("1.5") == thing("1,50") != thing("15") and thing("-12") != thing("12") and thing("1.5|2") == thing("2 | 1,5")                                  # a key with a fraction or a sign is a number too
    g = groups(["A", "Alpha|A", "Beta", "alpha | b", "B", "1,50", "1.5|7"]); assert g[0] == g[1] == g[3] == g[4] != g[2] and g[5] == g[6] and len(set(g)) == 3    # keys that accept a common answer are one thing, along the chain
    L = {"g": ("a", 1, [1, 1, 1], "doubt"), "r": ("b", 0, [1, 1, 1], "sure")}; hi = (np.zeros(3), np.ones(3), np.zeros(3), 3.0); lo = (np.zeros(3), np.ones(3), np.zeros(3), -3.0)
    assert decide(hi, lo, L)[5] == "doubt" and decide(lo, hi, L)[5] == "sure" and decide(hi, lo, {"g": None, "r": None})[5] == "none"                       # a fact is counted by the level of the side chosen, however likely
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
        r = os.path.join(t, "r"); put({r: npz(x=np.arange(3))}); assert sorted(os.listdir(t)) == ["a.npz", "b.txt", "r"] and np.load(r)["x"].tolist() == [0, 1, 2]      # a name with no ".npz" is the name written
    print("choose: the mathematics holds")
if __name__ == "__main__":
    if len(sys.argv) < 2: check()
    elif sys.argv[1] == "fit":
        d = sys.argv[2]; L = signs(d, sys.argv[3], [x[6:] for x in sys.argv[4:] if x.startswith("stage=")]); D = [None] * len(L)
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
    elif sys.argv[1] == "check":
        C = Choice(os.path.join(sys.argv[2], "choice.npz")); L = signs(sys.argv[2], sys.argv[3], [x[6:] for x in sys.argv[4:] if x.startswith("stage=")])
        for f in sorted({x["file"] for x in L}) + (["all"] if len({x["file"] for x in L}) > 1 else []):
            M = [x for x in L if f in ("all", x["file"])]; report(f, M, [decide(C.g, C.r, x, C.first) for x in M])
