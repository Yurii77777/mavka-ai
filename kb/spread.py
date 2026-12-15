# spread.py - association. A question lights the things it names; the light runs along the links; the answer is where the lights meet.
#
# One model, no rule per question and no list of stop words:
#   1. Sources. A stretch of the question that people use as a name (the book of names) is a source: the name as it is
#      written, or, when nobody writes it so, all the forms of the name together.
#   2. Senses. A name may mean several things; each gets the share that people give it (the book of names).
#   3. One step. From a named thing the light goes to the things it links to, by the share of its links that go there,
#      and to the things that link to it, by how much of each of them is about it. Half of the light each way.
#   4. The weight of a source: the share of the uses of the stretch in the texts that are links
#      ("париж" is often a name, "був" nearly never). A word that is no name weighs nothing.
#   5. The sense in context. A sense of a name is the more likely the more the light of the other sources reaches it.
#      "ключ" next to "замок" is the key of a lock: the lock links to it. The light is then sent again from the chosen senses.
#   6. The meeting. A thing is a good answer when every source reaches it: the chances of the sources are multiplied,
#      each to the power of its weight. Where a source does not reach, the thing keeps the chance of a blind guess.
#
#   Tried and dropped, both measured: to count the step from the side of the answer (of the answer's own links, the share
#   that goes to the named thing), and to measure the answer against a blind walk. Both lift things nobody knows:
#   an article with three links gives a third of itself to each. Also tried: to read the question in every way at once
#   (a sum over the cuts into names), and to learn the weight of a source on the lessons by its place in the question -
#   on the lessons both ranked the right thing lower than the plain product with the plain weight.
#
#   In the model (kb/kb.py, byname and learned): every name of the question gets its sense in the context of the others; the things
#   of the other names stand next to the subject, and the bond that is asked chooses between them. On with LIVE=1, off with SPREAD=0.
#   Checks: kb/senses.py (the sense of a word in context), three notebooks of questions (an answer to a question with a namesake and a hint).
#
# usage: python3 -I kb/spread.py data/kb data/tok.json think "Яка річка протікає через Париж?"
import sys, os, re, math, sqlite3
from copy import deepcopy
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import stem
import disk
import kernels
import turn
SEEN = 5; SPAN = 4; TINY = 0.001


class _Projection:
    """Both passes visit the same vertices, possibly in a different order."""
    def __init__(self, graph, src, more):
        vertices = dict.fromkeys(a for group in src for a, _ in group[4])
        edges = {a: graph.step(a) for a in vertices}
        extra = list(more) if src else []
        dtype = np.int32 if not extra or 0 <= min(extra) <= max(extra) <= np.iinfo(np.int32).max else np.int64
        ids = np.concatenate([x for x, _ in edges.values()] + [np.asarray(extra, dtype)])
        self.cols, positions = kernels.columns(ids)
        self.steps = {}
        start = 0
        for a, (_, weights) in edges.items():
            end = start + len(weights)
            self.steps[a] = positions[start:end], weights
            start = end
        self.extra = positions[start:]

    def light(self, src):
        values = np.zeros((len(src), len(self.cols)))
        # Reuse positions, never the sums. In particular a repeated destination
        # receives each contribution in the original order of this pass.
        for i, group in enumerate(src):
            for a, p in group[4]:
                indices, weights = self.steps[a]
                np.add.at(values[i], indices, p * weights)
        return self.cols, values


class Spread:
    def __init__(s, kb):                             # every array is a file read in place (kb/disk.py makes the derived ones): nothing as large as the store is held in memory
        d = kb.d + "/links"; s.kb = kb; s.names = kb.names(); disk.links(d); M = lambda f, t: disk.mm(d + "/" + f, t)
        s.off = M("off.i64", np.int64); s.dst = M("dst.i32", np.int32); s.cnt = M("cnt.u8", np.uint8); s.N = len(s.off) - 1
        s.W = M("w.f64", np.float64)                 # W: how many links a thing has
        s.ioff = M("in_off.i64", np.int64); s.isrc = M("in_src.i32", np.int32); s.icnt = M("in_cnt.u8", np.uint8)      # the same links read backwards
        s._uses = {}
    def meant(s, key): return s.names.execute("select art, n from sname where key = ? order by art", (key,)).fetchall()
    def uses(s, st):                                 # in how many passages the words stand, as a phrase
        key = " ".join(st)
        if key not in s._uses:
            if len(s._uses) >= 20_000: s._uses.clear()
            try: s._uses[key] = s.kb.df(st[0]) if len(st) == 1 else s.kb.t.execute("select count(*) from f where f match ?", ('body : "' + key + '"',)).fetchone()[0]
            except sqlite3.OperationalError: s._uses[key] = 0
        return s._uses[key]
    def sources(s, q):                               # -> [(place, length, the words, weight, [(thing, share)])]
        ws = re.findall(r"[\w'’-]+", q); n = len(ws); out = []
        for i in range(n):
            for m in range(1, min(SPAN, n - i) + 1):
                st = [stem(w) for w in ws[i:i + m]]
                if not all(st): continue
                # the name as it is written, when people write it so ("Стефаник" is not "Стефан"); else all the forms of the name together
                rows = s.names.execute("select art, n from name where name = ? order by art", (" ".join(ws[i:i + m]).lower(),)).fetchall(); tot = sum(r[1] for r in rows)
                if tot < SEEN: rows = s.meant(" ".join(st)); tot = sum(r[1] for r in rows)
                if tot < SEEN: continue
                share = tot / (max(s.uses(st), tot) + 1.0)
                if share < TINY: continue                                         # a stretch that is a name less than once in a thousand uses changes nothing; it is left out to save the work
                rows = sorted(rows, key=lambda r: -r[1])[:8]; out.append((i, m, " ".join(ws[i:i + m]).lower(), share, [(a, c / tot) for a, c in rows]))
        return out
    def step(s, a):                                  # one step of the light from the thing a: the things it reaches, each with its chance against a blind guess
        o0, o1 = int(s.off[a]), int(s.off[a + 1]); i0, i1 = int(s.ioff[a]), int(s.ioff[a + 1])
        to = np.asarray(s.dst[o0:o1]); wo = np.asarray(s.cnt[o0:o1], np.float64); fr = np.asarray(s.isrc[i0:i1]); wi = np.asarray(s.icnt[i0:i1], np.float64) / np.maximum(s.W[fr], 1.0)
        wo = wo / wo.sum() if len(wo) else wo; wi = wi / wi.sum() if len(wi) else wi; h = 0.5 if len(wo) and len(wi) else 1.0
        return np.concatenate([to, fr]), np.concatenate([wo * h, wi * h]) * s.N
    def light(s, src, more=()):                      # for every source: how many times more likely than a blind guess its light reaches each thing
        return _Projection(s, src, more).light(src)
    @turn.reuse(deepcopy, connection=lambda s: s.kb.t)
    def think(s, q, top=10):
        src = s.sources(q)
        if not src: return {"sources": [], "senses": [], "things": []}
        k = np.array([x_[3] for x_ in src]); named = [a for x_ in src for a, _ in x_[4]]
        projection = _Projection(s, src, named)
        cols, L = projection.light(src)
        at = dict(zip(named, projection.extra.tolist()))
        senses = []
        for j, (i, m, span, kj, ss) in enumerate(src):      # the sense in context: what people mean by the name, times how well the other sources reach the thing
            oth = [o for o in range(len(src)) if o != j]; ko = sum(k[o] for o in oth) or 1.0
            sc = [(p * math.exp(sum(k[o] * math.log(L[o, at[a]] + 1.0) for o in oth) / ko), a, p) for a, p in ss]; z = sum(x[0] for x in sc) or 1.0
            senses.append((span, kj, sorted(((v / z, a, p) for v, a, p in sc), reverse=True)))
        src2 = [x_[:4] + ([(a, v) for v, a, _ in ss],) for x_, (_, _, ss) in zip(src, senses)]
        cols, L = projection.light(src2)             # the light again, from the senses the context chose
        # The meeting: the chances of the sources are multiplied, each to the power of its weight. Where a source does not
        # reach, the thing keeps the chance of a blind guess (the 1 under the logarithm: the light is counted against it).
        score = (k[:, None] * np.log(L + 1.0)).sum(0) / k.sum(); hit = (L > 0).sum(0)
        hit[projection.extra] = 0                    # a thing the question names itself is not the answer
        cand = np.nonzero(hit)[0]; o = cand[np.argsort(-score[cand])][:top]
        return {"sources": src2, "senses": senses, "things": [(int(cols[a]), float(score[a]), int(hit[a])) for a in o]}
if __name__ == "__main__":
    if len(sys.argv) < 5 or sys.argv[3] != "think" or not os.path.isfile(sys.argv[1] + "/kb.sqlite") or not os.path.isfile(sys.argv[2]): sys.exit('usage: spread.py data/kb data/tok.json think "QUESTION" ...      the store and the tokenizer must be there')
    from kb import KB
    kb = KB(sys.argv[1], sys.argv[2])
    sp = Spread(kb); T = lambda a: kb.c.execute("select title from art where id = ?", (a,)).fetchone()[0]
    for q in sys.argv[4:]:
        r = sp.think(q); print(q)
        for span, k, ss in r["senses"]: print(f"  «{span}» weight {k:.2f}: " + "; ".join(f"{T(a)} {v:.2f} (people {p:.2f})" for v, a, p in ss[:4]))
        for a, sc, h in r["things"]: print(f"    {sc:7.2f}  lit by {h}  {T(a)}")
