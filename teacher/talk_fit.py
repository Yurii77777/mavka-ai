# talk_fit.py - which readings of a user's words say a fact that holds: learned from dialogs the teacher marked.
#
# The reader (lang/uk/utter.py) gives every reading the cases allow, each with marks of how it was said: the verb, its
# tense and aspect, a denial, a verb under another verb, a conjunction, the words left over, which case the thing stood
# in. Which of them to believe is not declared: P(the reading says a fact that holds | its marks) is a logistic
# regression over the marks, fitted here.
#   the lessons   dialogs with the whole state after every turn (docs/talk.md). A dialog is walked; at every statement
#                 each reading is tried on the talk as it stands and taken back: it is right when the fact it adds is
#                 a fact the examiner wrote for that turn, wrong when it adds another. The walk goes on by a right one.
#   the fit       the weights w and b that are likeliest under the prior N(0, 1) on every weight (Newton's method).
#                 A mark never seen has the weight 0: a verb the lessons do not have is judged by the grammar around it.
# The weights: data/kb/talk.json.
#
# The lessons are talks that were poured (teacher/talks.py makes the events, kb/pour.py pours them): no notebook is read here.
#
# usage: python3 -I teacher/talk_fit.py STORE STAGE [STAGE ...]    fit on the talks of the stages, write the weights; and how they do on talks
#                                                                  they did not see (five parts, each judged by weights fitted on the other four)
import sys, os, json, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lang", "uk"))      # the reader of a user's words is of the language
import talk_exam as X, utter
def lessons(R, D):                                   # dialogs -> [(the marks of a reading, is it right)]
    out = []
    for d in D:
        T = X.new(); gold = []
        for t in d["turns"]:
            T.t += 1; came = X.change(gold, t["state"])[0] if t["kind"] == "tell" else []; gold = t.get("state", gold)
            for c in R.read(t["say"]):
                if any(A["act"] == "ask" for A in c["alts"]): T.one(c, *T.choose(c)); continue
                good = None
                for A in c["alts"]:
                    if T.rank(A) >= 100: continue    # it points at a thing and none is there: no reading to judge
                    keep = T.mark(); before = T.holds(); r = T.one(c, A); adds = [x for x in T.holds() if x not in before]; T.back(keep)
                    if r["did"] not in ("told", "noted") or not adds: continue
                    y = all(any(X.same([x], [g]) for g in came) for x in adds); out.append((A["marks"], y, d["dialog"]))
                    if y and good is None: good = A
                T.one(c, good) if good else T.unread(c)
    return out
def fit(L, prior=1.0):                               # the lessons -> {"b": .., "w": {mark: ..}}
    names = sorted({m for marks, _, _ in L for m in marks}); at = {m: i for i, m in enumerate(names)}; Xm = np.zeros((len(L), len(names) + 1)); Xm[:, -1] = 1.0; y = np.array([float(v) for _, v, _ in L])
    for i, (marks, _, _) in enumerate(L):
        for m in set(marks): Xm[i, at[m]] = 1.0
    w = np.zeros(Xm.shape[1]); P = np.full(Xm.shape[1], prior); P[-1] = 1e-6      # the free term has next to no prior
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-Xm @ w)); g = Xm.T @ (y - p) - P * w; H = (Xm * (p * (1 - p))[:, None]).T @ Xm + np.diag(P); step = np.linalg.solve(H, g); w += step
        if np.abs(step).max() < 1e-9: break
    return {"b": float(w[-1]), "w": {m: float(w[i]) for m, i in at.items()}, "lessons": len(L), "right": int(y.sum())}
if __name__ == "__main__":
    import disk, world
    R = utter.Reader(); D = [{"dialog": t["talk"], "turns": t["turns"]} for t in world.World(disk.world(sys.argv[1])).talks(sys.argv[2:])]
    if not D: sys.exit(f"{sys.argv[1]}: no talk of the stages {', '.join(sys.argv[2:])} was poured: the weights are not written")
    L = lessons(R, D); print(f"{len(D)} dialogs: {len(L)} readings that add a fact, right {sum(y for _, y, _ in L)}, wrong {sum(not y for _, y, _ in L)}")
    S = None; K = 5
    for k in range(K):                               # each part judged by weights that did not see it
        part = [d for i, d in enumerate(D) if i % K == k]; seen = {d["dialog"] for d in part}; w = fit([x for x in L if x[2] not in seen]); s = X.score(part, R, w); S = s if S is None else X.add(S, s)
    X.report(f"dialogs not seen by the weights that judge them ({K} parts)", S)
    w = fit(L); json.dump(w, open(os.path.join(sys.argv[1], "talk.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0); top = sorted(w["w"].items(), key=lambda x: x[1])
    print(f"the weights: {len(w['w'])} marks, the free term {w['b']:.2f} -> {os.path.join(sys.argv[1], 'talk.json')}\n  against a fact: " + ", ".join(f"{m} {v:.1f}" for m, v in top[:16]) + "\n  for a fact:     " + ", ".join(f"{m} {v:.1f}" for m, v in top[-16:][::-1]))
