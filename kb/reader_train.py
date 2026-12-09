# reader_train.py - teach the reader: from questions with their right answers.
# The questions come as lessons that were poured (kb/pour.py): the questions of a stage, or of every stage that was fed
# to experience (kb/exp.py). No file of questions is read here: a lesson enters the store as a typed event.
# For every question the store gives up to 40 candidate facts with 14 signs each, and two more from the vectors when
# the store has them: 16 (kb.py answer). The reader is one weight per sign and per kind of question, fitted so that the
# right candidate gets the highest score.
# The signs are brought to mean 0 and deviation 1 over all the questions, also where a reader is judged on a part it did not
# learn from: that part shares the mean and the deviation, so the measure and the bar "sure" taken from it flatter a little.
# usage: python3 -I kb/reader_train.py data/kb data/tok.json stage=reader               the reader of the school -> reader.npz
#        python3 -I kb/reader_train.py data/kb data/tok.json fed out=reader-exp.npz     from every question told in the stages that were fed; where to save
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import stem
from kb import KB
import mark, choose
os.environ["NOREADER"] = "1"
d, tokp = sys.argv[1:3]
kb = KB(d, tokp); t0 = time.time()
qs = {"year": [], "name": [], "any": [], "place": [], "num": []}
FED = "fed" in sys.argv[3:]
if FED:                                               # every question told with its right answer in the stages that were fed to experience, each once
    for q, g in kb.graph().execute("select q, min(right) from told where right is not null and stage in (select stage from fed) group by q order by min(rowid)"): qs[kb.kind2(q)].append((q, g))
STAGES = [x[6:] for x in sys.argv[3:] if x.startswith("stage=")]
for st in STAGES:                                     # lessons that were poured (kb/pour.py): the questions of a stage with their keys
    for q, g in kb.graph().execute("select q, right from told where stage = ? and right is not null order by rowid", (st,)): qs[kb.kind2(q)].append((q, g))
if not FED and not STAGES: sys.exit("usage: reader_train.py data/kb data/tok.json stage=NAME ... | fed [out=reader-exp.npz]")
data = {}; allF = []
for kind, lst in qs.items():
    rows = []; miss = 0
    for q, gold in lst:
        r = kb.answer(q, raw=True)
        if not r: miss += 1; continue
        keys, F, shown = r
        y = next((i for i, k in enumerate(keys) if k == stem(gold) or mark.right(shown[k], gold)), None)       # the same word in another form (a question cut from the store), or right by the one measure of the project (kb/mark.py)
        if y is None: miss += 1; continue
        rows.append((F, y)); allF.append(F)
    data[kind] = rows; print(f"  {kind}: {len(rows)} questions have the right fact among the candidates, {miss} do not  [{time.time()-t0:.0f}s]", flush=True)
OUT = next((x[4:] for x in sys.argv[3:] if x.startswith("out=")), "reader.npz"); LEAST = 15      # LEAST: a kind of question is fitted on so many questions or more
if not any(len(rows) >= LEAST for rows in data.values()):      # one usable question is not a reader: weights of zero must not take the place of fitted ones
    sys.exit(f"no kind of question of {', '.join(STAGES + ['the stages that were fed'] * FED)} has {LEAST} questions with the right fact among the candidates ({', '.join(f'{k} {len(v)}' for k, v in data.items())}): nothing to fit, {d}/{OUT} is left as it was")
A = np.concatenate(allF); mu = A.mean(0); sd = A.std(0) + 1e-6; W = {}
def fit(rows, steps=300, lr=0.05):
    w = np.zeros(len(mu)); m = np.zeros_like(w); v = np.zeros_like(w)
    for it in range(1, steps + 1):
        g = np.zeros_like(w)
        for F, y in rows:
            X = (F - mu) / sd; z = X @ w; p = np.exp(z - z.max()); p /= p.sum(); g += X[y] - p @ X
        g = g / len(rows) - 0.01 * w; m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g; w += lr * (m / (1 - 0.9 ** it)) / (np.sqrt(v / (1 - 0.999 ** it)) + 1e-8)
    return w
confs = []
for kind, rows in data.items():
    if len(rows) < LEAST: continue                      # too few questions to fit a kind on: what it gets instead is said below
    # how sure the reader may be is measured on questions it did not learn from: five parts, each read by a reader fitted on the other four,
    # so every question is such a question once and the measure does not hang on one lucky cut
    hand = sum(y == 0 for F, y in rows); ok = 0
    for k in range(5):
        w = fit([r for i, r in enumerate(rows) if i % 5 != k])
        for F, y in rows[k::5]:
            z = ((F - mu) / sd) @ w; p = np.exp(z - z.max()); p /= p.sum(); ok += int(p.argmax() == y); confs.append((float(p.max()), p.argmax() == y))
    print(f"  {kind}: on {len(rows)} questions, each read by a reader that did not learn from it: hand formula {hand} right, learned reader {ok} right")
    W[kind] = fit(rows)
for k in ("year", "num", "name", "place", "any"):
    if k in W: continue
    o = {"num": "year", "place": "name"}.get(k, "any"); lent = o in W; W[k] = W.get(o, np.zeros(len(mu)))
    print(f"  {k}: too few questions ({len(data[k])}): " + (f"the weights of «{o}» are saved for it" if lent else "weights of zero are saved for it: the order of the hand formula, and every candidate equally likely"))
confs.sort(reverse=True); sure = 0.99
for th in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4):
    c = [o for p, o in confs if p >= th]
    if c: print(f"  confidence >= {th}: {len(c)} answers, {sum(c)} right ({sum(c)/len(c)*100:.0f}%)")
    if c and sum(c) / len(c) >= 0.93: sure = th
choose.put({d + "/" + OUT: lambda t: np.savez(t, mu=mu, sd=sd, w=np.array(W, dtype=object), sure=sure)}); print(f"saved {d}/{OUT}; sure from confidence {sure}")
