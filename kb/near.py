# near.py - the neighbours of a word. Experience (kb/exp.py) teaches a link of one word: "зняв" -> режисер. By itself it says
# nothing about "режисував" or "відзняв": every word would have to learn from nothing. Here a link learned by a word is lent
# to the words that stand in the same surroundings in the text.
#
# Where the neighbours come from: the vectors of words (kb/vec.c, data/kb/wv.f32) were learned from the surroundings of every
# word of the store. The links of experience hang on stems (kb/common.py), so the neighbours are counted for stems: the vector
# of a stem is the sum of the vectors of its words, each weighed by how often it was read. Counted once, kept on the disk:
# data/kb/near.sqlite, the table near(a, b, sim) - the K nearest stems of every stem, not farther than FLOOR.
#
# How a link is lent (spread): a neighbour b of the word a gets the strength of the link a -> concept, times how near b is,
# times SHARE. Only what a word learned itself is lent: one step, a neighbour of a neighbour gets nothing. What a word
# learned itself and what its neighbours lend it are added and kept within -1..+1. A link told bad is lent too: the neighbours
# of a word that misleads are trusted less.
# Two rules keep rumours out. Only a link the word knows is lent: one at its full strength, told by five different questions.
# And a word that knows by itself what it means for answers of some shape (a year, a name) is lent nothing of that shape:
# its own experience outweighs what the neighbours say. So does its own "no": a word that was judged for a concept and
# did not hold ("фільм" -> режисер: once right, once wrong) is not lent that concept.
# Nothing is stored about the lent links: they are counted when the model starts, from the log of experience as it is now.
# So a stage taken back takes its lent links with it.
#
# The switch: NEAR=0 turns the neighbours off (the links of experience stay, each on its own word).
#   python3 -I kb/near.py data/kb build [TOP]      count the neighbours of every stem (once, about a minute)
#   python3 -I kb/near.py data/kb of слово ...     the neighbours of a word, to look at them
import sys, os, time, sqlite3
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import stem
TOP = 300000        # the words that are read often enough to have a place of their own
K = 12              # how many neighbours of a stem are kept on the disk
FLOOR = 0.6         # and how far the farthest of them may be
TAU = 0.7           # a neighbour is lent a link when it is at least this near
SHARE = 1.2         # and gets the link times how near it is, times this: the nearest neighbours (0.83 and nearer) get it whole
# TAU and SHARE were chosen on a notebook of questions said in other words and checked on the notebooks of feedback, not on an exam.
class Near:
    def __init__(s, d):
        f = d + "/near.sqlite"; s.c = sqlite3.connect(f"file:{f}?mode=ro", uri=True) if os.path.exists(f) and os.environ.get("NEAR") != "0" else None; s._of = {}
    def on(s): return s.c is not None
    def of(s, a, tau=None):                             # the neighbours of a stem: [(stem, how near)], the nearest first
        if s.c is None: return []
        r = s._of.get(a)
        if r is None:                                   # nearness has no direction: b is near a when either keeps the other among its nearest
            m = {}
            for b, x in s.c.execute("select b, sim from near where a = ? union all select a, sim from near where b = ?", (a, a)): m[b] = max(x, m.get(b, 0.0))
            r = s._of[a] = sorted(m.items(), key=lambda z: -z[1])
        t = TAU if tau is None else tau; return [(b, x) for b, x in r if x >= t]
    def spread(s, links, shape=None):                   # {(word, concept): strength} learned -> {(word, concept): (strength lent, [(from, how near, its strength)])}
        # What a word learned itself outweighs what its neighbours say: "помер" stands near "народився", but it learned that of the
        # years it means the date of death. So a word that has its own link to a concept of some shape is lent no other concept of that shape.
        # And only what a word knows is lent - a link at its full strength, told by five different questions. A link told once is
        # one case, not a rule: lent to twelve neighbours it would be twelve rumours.
        out = {}; own = {}
        for (a, f), v in links.items():
            if v >= 1.0 and shape: own.setdefault(a, set()).add(shape.get(f))
        for (a, f), v in links.items():
            if abs(v) < 1.0: continue
            for b, x in s.of(a):
                if shape and shape.get(f) in own.get(b, ()): continue
                if links.get((b, f), 1.0) <= 0: continue    # the word was judged for this very concept and it did not hold: its own "no" stands
                e = out.setdefault((b, f), [0.0, []]); e[0] += v * x * SHARE; e[1].append((a, x, v))
        return {k: (max(-1.0, min(1.0, v)), sorted(src, key=lambda z: -abs(z[1] * z[2]))) for k, (v, src) in out.items()}
def build(d, top=TOP):
    import numpy as np
    t0 = time.time(); ws = []; cn = []
    for i, l in enumerate(open(d + "/vocab.tsv", encoding="utf-8")):
        if i >= top: break
        w, c = l.rstrip("\n").split("\t"); ws.append(w); cn.append(int(c))
    V = sum(1 for _ in open(d + "/vocab.tsv", encoding="utf-8")); wv = np.memmap(d + "/wv.f32", dtype=np.float32, mode="r").reshape(V, -1)
    M = np.asarray(wv[:len(ws)]); M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    ids = {}; rows = []
    for i, w in enumerate(ws):
        if not w.isalpha(): continue                    # a number has no neighbours worth lending to
        t = stem(w)
        if t and len(t) >= 3: rows.append((ids.setdefault(t, len(ids)), i))
    if len(ids) < 2: sys.exit(f"near: {len(ids)} stems in {d}/vocab.tsv: a stem needs another to be its neighbour")
    S = np.zeros((len(ids), M.shape[1]), dtype=np.float32); cnt = np.array(cn, dtype=np.float32)
    r = np.array([a for a, _ in rows]); w = np.array([b for _, b in rows]); np.add.at(S, r, M[w] * cnt[w][:, None])
    S /= np.linalg.norm(S, axis=1, keepdims=True) + 1e-9; names = list(ids); print(f"  {len(names)} stems of the {len(ws)} most read words  [{time.time()-t0:.0f}s]", flush=True)
    f = d + "/near.sqlite"; tmp = f + ".new"
    if os.path.exists(tmp): os.remove(tmp)
    k = min(K, len(names) - 1)                           # a small store has fewer stems than neighbours to keep
    c = sqlite3.connect(tmp); c.execute("create table near(a text, b text, sim real)"); n = 0; B = max(100, 200_000_000 // len(names))      # a block of the table of cosines stays under a gigabyte
    for p in range(0, len(names), B):
        C = S[p:p + B] @ S.T; C[np.arange(len(C)), np.arange(p, p + len(C))] = -1.0          # a stem is not its own neighbour
        top = np.argpartition(-C, k, axis=1)[:, :k]; out = []
        for i in range(len(C)):
            for j in sorted(top[i], key=lambda j: -C[i, j]):
                if C[i, j] >= FLOOR: out.append((names[p + i], names[j], round(float(C[i, j]), 3)))
        c.executemany("insert into near values (?,?,?)", out); n += len(out)
    c.execute("create index near_a on near(a)"); c.execute("create index near_b on near(b)"); c.commit(); c.close()
    if not n: os.remove(tmp); sys.exit(f"near: no stem has a neighbour as near as {FLOOR}: the index of before is kept")
    os.replace(tmp, f)
    print(f"  {n} neighbours kept (the {K} nearest, not farther than {FLOOR}); saved {f}  [{time.time()-t0:.0f}s]")
if __name__ == "__main__":
    d, cmd = (sys.argv[1:3] + ["", ""])[:2]; rest = sys.argv[3:]; ok = cmd == "build" and (not rest or len(rest) == 1 and rest[0].isascii() and rest[0].isdigit()) or cmd == "of" and bool(rest)      # one argument too many is refused
    none = [f for f in (("vocab.tsv", "wv.f32") if cmd == "build" else ("near.sqlite",)) if not os.path.isfile(d + "/" + f)]
    if not ok or none: sys.exit("usage: near.py data/kb build [TOP] | data/kb of WORD ..." + (f"\n  no file {d}/{none[0]}" if ok else ""))
    if cmd == "build":
        import vec
        vec.whole(d); build(d, int(rest[0]) if rest else TOP)      # the table of the words is read here beside its pair: not while a new pair is put in place, or was stopped there
    elif cmd == "of":
        nr = Near(d)
        for w in sys.argv[3:]:
            t = stem(w); print(f"{w} («{t}»): " + (", ".join(f"{b} {x:.2f}" for b, x in nr.of(t, FLOOR)) or "no neighbours"))
