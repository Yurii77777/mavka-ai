# reader_train.py - teach the reader: from questions with their right answers.
# The questions come as lessons that were poured (kb/pour.py): the questions of a stage, or of every stage that was fed
# to experience (kb/exp.py). No file of questions is read here: a lesson enters the store as a typed event.
# For every question the store gives up to 40 candidate facts with 14 signs each, and two more from the vectors when
# the store has them: 16 (kb.py answer). The reader is one weight per sign and per kind of question, fitted so that the
# right candidate gets the highest score. A candidate is right when the measure of the project says so (kb/mark.py);
# every such candidate of a question is right ("Rome|Roma"): the reader is fitted to give them the most together, and is
# right when it likes any of them most. A question with candidates and no right one among them teaches nothing, and
# is answered all the same: it stays in the measure of how sure the reader may be, as a wrong answer of the confidence
# the reader has there (a reader fitted without its part, as for every other question).
# A question is one example, in however many stages it stands; the parts a reader is judged on are cut by the question.
# Two lessons that teach one question with different keys: every way of both keys is right, and the run says how many such.
# The signs are brought to mean 0 and deviation 1 over all the questions, also where a reader is judged on a part it did not
# learn from: that part shares the mean and the deviation, so the measure and the bar "sure" taken from it flatter a little.
# usage: python3 -I kb/reader_train.py data/kb data/tok.json stage=reader               the reader of the school -> reader.npz
#        python3 -I kb/reader_train.py data/kb data/tok.json fed out=reader-exp.npz     from every question told in the stages that were fed; where to save
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from kb import KB, liked
import mark, choose
os.environ["NOREADER"] = "1"
USE = "usage: reader_train.py data/kb data/tok.json stage=NAME ... | fed [out=reader-exp.npz]"
FED = "fed" in sys.argv[3:]; OUTS = [x[4:] for x in sys.argv[3:] if x.startswith("out=")]; OUT = OUTS[0] if OUTS else "reader.npz"
STAGES = list(dict.fromkeys(x[6:] for x in sys.argv[3:] if x.startswith("stage=")))      # a stage named twice is one stage: its questions must not stand on both sides of a cut
# the arguments first: the model is opened only by a command that is whole. The file is written into the store, under a name with no folder in it
if len(sys.argv) < 4 or not (FED or STAGES) or "" in STAGES or len(OUTS) > 1 or not OUT or os.path.basename(OUT) != OUT or OUT in (".", "..") or not all(x == "fed" or x[:6] == "stage=" or x[:4] == "out=" for x in sys.argv[3:]): sys.exit(USE)
d, tokp = sys.argv[1:3]; NAMES = ("mu", "sd", "w", "sure"); no = choose.room(os.path.join(d, OUT), NAMES)      # the arrays of a reader: its file takes the place of a reader only, never of a book of the store or of another fit (kb/choose.py, room)
if no: sys.exit(f"{d}/{OUT}: {no}; the model is not opened, nothing is written")
if not os.path.isdir(d) or not os.path.exists(tokp): sys.exit(f"not there: {', '.join(x for x in (d, tokp) if not os.path.exists(x)) or d + ' is no folder'}; the model is not opened, nothing is written")
kb = KB(d, tokp); t0 = time.time()
qs = {"year": [], "name": [], "any": [], "place": [], "num": []}; K = {}
def take(q, g):                                       # a question met again, in another stage or in other capitals and spaces, is the same example: its key is every way of every key it was given, each once
    n = choose.one(q); K[n] = (K[n][0] if n in K else q, list(dict.fromkeys((K[n][1] if n in K else []) + ["|".join(w.strip() for w in g.split("|"))])))
if FED:                                               # every question with its right answer that was fed to experience, each once: the lessons of a fed stage up to the last one that was answered (kb/exp.py, FED)
    if "upto" not in [r[1] for r in kb.graph().execute("pragma table_info(fed)")]: sys.exit(f"{d}: the store does not say yet which lessons were fed: run kb/exp.py refit, it calls this")
    for q, g in kb.graph().execute("select t.q, t.right from told t join fed f on f.stage = t.stage where t.right is not null and t.eid <= f.upto order by t.rowid").fetchall(): take(q, g)
none = [st for st in STAGES if not kb.graph().execute("select 1 from told where stage = ? and right is not null limit 1", (st,)).fetchone()]
if none: sys.exit(f"{d}: no lesson with a key of the stage {', '.join(none)} was poured: nothing is fitted or written")      # one stage named wrongly among several is an error, not a smaller fit
for st in STAGES:                                     # lessons that were poured (kb/pour.py): the questions of a stage with their keys
    for q, g in kb.graph().execute("select q, right from told where stage = ? and right is not null order by rowid", (st,)).fetchall(): take(q, g)
two = [(q, g) for q, g in K.values() if len(g) > 1]
if two: print(f"  {len(two)} questions are taught with different keys, every way of every key is taken for right: " + "; ".join(f"{q} [{' / '.join(g)}]" for q, g in two[:5]) + (" ..." if len(two) > 5 else ""), flush=True)
for q, g in K.values(): qs[kb.kind2(q)].append((q, "|".join(dict.fromkeys(w for k in g for w in k.split("|")))))
data = {}; allF = []; lost = {}                        # lost: the questions of a kind with candidates and no right one -> [(the signs, the part)]
for kind, lst in qs.items():
    rows = []; miss = 0; lost[kind] = []
    for q, gold in lst:
        r = kb.answer(q, raw=True)
        if not r: miss += 1; continue
        keys, F, shown = r
        y = np.array([mark.right(shown[k], gold) for k in keys])      # right by the one measure of the project (kb/mark.py), as the answer will be judged: a stem cut alike is not enough. Every candidate it takes is right
        if not y.any(): miss += 1; lost[kind].append((F, choose.part(choose.one(q)))); continue
        rows.append((F, y, choose.part(choose.one(q)))); allF.append(F)      # the part of a question is its own, wherever its row stands
    data[kind] = rows; print(f"  {kind}: {len(rows)} questions have the right fact among the candidates, {miss} do not  [{time.time()-t0:.0f}s]", flush=True)
LEAST = 15                                            # a kind of question is fitted on so many questions or more
if not any(len(rows) >= LEAST for rows in data.values()):      # one usable question is not a reader: weights of zero must not take the place of fitted ones
    sys.exit(f"no kind of question of {', '.join(STAGES + ['the stages that were fed'] * FED)} has {LEAST} questions with the right fact among the candidates ({', '.join(f'{k} {len(v)}' for k, v in data.items())}): nothing to fit, {d}/{OUT} is left as it was")
A = np.concatenate(allF); mu = A.mean(0); sd = A.std(0) + 1e-6; W = {}
def fit(rows, steps=300, lr=0.05):                    # the most likely weights: the right candidates of a question get, together, as much of the probability as can be
    w = np.zeros(len(mu)); m = np.zeros_like(w); v = np.zeros_like(w)
    for it in range(1, steps + 1):
        g = np.zeros_like(w)
        for F, y, _ in rows:
            X = (F - mu) / sd; z = X @ w; p = np.exp(z - z.max()); p /= p.sum(); r = p * y; g += (r / r.sum()) @ X - p @ X      # with one right candidate: its signs less the mean ones, as before
        g = g / len(rows) - 0.01 * w; m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g; w += lr * (m / (1 - 0.9 ** it)) / (np.sqrt(v / (1 - 0.999 ** it)) + 1e-8)
    return w
confs = []
for kind, rows in data.items():
    if len(rows) < LEAST: continue                      # too few questions to fit a kind on: what it gets instead is said below
    # how sure the reader may be is measured on questions it did not learn from: five parts, each read by a reader fitted on the other four,
    # so every question is such a question once and the measure does not hang on one lucky cut
    hand = sum(int(y[0]) for F, y, _ in rows); ok = 0; judged = 0; wrong = 0
    for k in range(5):
        rest = [r for r in rows if r[2] != k]; gone = [F for F, part in lost[kind] if part == k]
        if not rest or len(rest) == len(rows) and not gone: continue      # a part with no question, or with all of them: nothing to judge there
        w = fit(rest)
        for F in gone: p, o = liked(F, mu, sd, w); wrong += 1; confs.append((float(p[o[0]]), False))      # no candidate is right: whichever the reader likes most is a wrong answer, as sure as it is
        for F, y, part in rows:
            if part != k: continue
            p, o = liked(F, mu, sd, w); judged += 1; ok += int(y[o[0]]); confs.append((float(p[o[0]]), bool(y[o[0]])))      # the candidate the reader answers with (kb/kb.py, liked): of those liked alike, the same one
    if judged: print(f"  {kind}: on {judged} questions, each read by a reader that did not learn from it: hand formula {hand} right, learned reader {ok} right; {wrong} more have no right fact among the candidates: wrong, whatever is liked most, and counted so in the confidence")
    else: print(f"  {kind}: all its {len(rows)} questions fall into one part: NOT JUDGED. The weights are fitted on them and saved; nothing says how often they are right, and the bar «sure» takes nothing from this kind")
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
choose.put({os.path.join(d, OUT): choose.npz(**dict(zip(NAMES, (mu, sd, np.array(W, dtype=object), sure))))}); print(f"saved {d}/{OUT}; sure from confidence {sure}")
