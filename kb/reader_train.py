# reader_train.py - teach the reader without a human: the questions and their answers are cut from the encyclopedia itself.
#   years   "(1814 ... — 1861 ...)" in the first sentence of an article about a person -> "Коли народився X?", "Коли помер X?"
#   names   "«W» — роман ... Івана Франка" -> "Хто написав роман «W»?"
#   places  "Столиця — Y" in an article with a one-word title -> "Яка столиця X?"
# For every question the store gives up to 40 candidate facts with 14 signs each (kb.py answer). The reader is one
# weight per sign and per kind of question, fitted so that the right candidate gets the highest score.
# usage: python3 -I kb/reader_train.py data/kb data/tok.json [questions per kind=500]
#        python3 -I kb/reader_train.py data/kb data/tok.json lessons.tsv [out=reader-exp.npz]   from questions with right answers; where to save
import sys, os, re, random, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import stem
from kb import KB
import mark
os.environ["NOREADER"] = "1"
d, tokp = sys.argv[1:3]; NQ = next((int(x) for x in sys.argv[3:] if x.isdigit()), 500)
kb = KB(d, tokp); rnd = random.Random(3); t0 = time.time()
qs = {"year": [], "name": [], "any": [], "place": [], "num": []}
LESSONS = next((x for x in sys.argv[3:] if x.endswith(".tsv")), None)
if LESSONS:                                           # lessons written by a teacher: question, tab, the string a right answer holds
    for l in open(LESSONS, encoding="utf-8"):
        if l.strip(): q, g = l.rstrip("\n").split("\t"); qs[kb.kind2(q)].append((q, g))
else:
    arts = kb.c.execute("select id, title, p0, np from art where np >= 6").fetchall(); rnd.shuffle(arts)
    PAT = re.compile(r"(ович|евич|йович|івна|ївна|ич)$"); CAPW = r"[А-ЯІЇЄҐ][а-яіїєґ']+"
    for a, title, p0, n in arts:
        if all(len(v) >= NQ for v in qs.values()): break
        sn = kb.sents(p0)
        if not sn: continue
        lead = sn[0]; w = title.split()
        if len(qs["year"]) < NQ and 2 <= len(w) <= 3 and "(" not in title:
            m = re.search(r"\(([^()]*?)(\d{4})([^()]*?)—([^()]*?)(\d{4})[^()]*\)", lead)
            if m and 1000 < int(m.group(2)) < int(m.group(5)) < 2024 and int(m.group(5)) - int(m.group(2)) < 105:
                name = f"{w[1]} {w[0]}" if len(w) == 3 and PAT.search(w[2]) else title
                qs["year"].append((f"Коли народився {name}?", m.group(2)) if rnd.random() < 0.5 else (f"Коли помер {name}?", m.group(5)))
        if len(qs["name"]) < NQ:
            m = re.match(r"^«([^»]{3,40})»[^.]{0,60}?— [^.]{0,60}?(роман|повість|поема|п'єса|драма|оповідання|новела|комедія|трагедія|казка)[^.]{0,100}?(" + CAPW + r")\s+(" + CAPW + ")", lead)
            if m: qs["name"].append((f"Хто написав {m.group(2).replace('поема', 'поему').replace('драма', 'драму').replace('новела', 'новелу').replace('комедія', 'комедію').replace('трагедія', 'трагедію').replace('казка', 'казку').replace('п' + chr(39) + 'єса', 'п' + chr(39) + 'єсу')} «{m.group(1)}»?", m.group(4)))
        if len(qs["any"]) < NQ and len(w) == 1:
            m = re.search(r"[Сс]толиця\s*(?:—|-|:)\s*(?:місто\s+)?(" + CAPW + ")", " ".join(s for p in range(p0, p0 + min(n, 3)) for s in kb.sents(p)))
            if m and stem(m.group(1)) != stem(title): qs["any"].append((f"Яка столиця {title}?", m.group(1)))
    print("questions cut from the store: " + ", ".join(f"{k} {len(v)}" for k, v in qs.items()) + f"  [{time.time()-t0:.0f}s]", flush=True)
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
A = np.concatenate(allF); mu = A.mean(0); sd = A.std(0) + 1e-6; W = {}; val = {}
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
    if len(rows) < 15: print(f"  {kind}: too few questions, the hand formula stays"); continue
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
    W.setdefault(k, W.get({"num": "year", "place": "name"}.get(k, "any"), np.zeros(len(mu))))
confs.sort(reverse=True); sure = 0.99
for th in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4):
    c = [o for p, o in confs if p >= th]
    if c: print(f"  confidence >= {th}: {len(c)} answers, {sum(c)} right ({sum(c)/len(c)*100:.0f}%)")
    if c and sum(c) / len(c) >= 0.93: sure = th
OUT = next((x[4:] for x in sys.argv[3:] if x.startswith("out=")), "reader.npz")
np.savez(d + "/" + OUT, mu=mu, sd=sd, w=np.array(W, dtype=object), sure=sure); print(f"saved {d}/{OUT}; sure from confidence {sure}")
