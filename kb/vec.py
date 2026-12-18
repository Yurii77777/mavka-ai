# vec.py - meaning as a place in space. A word is a vector (kb/vec.c); a passage is the weighted sum of its words plus the
# title of its article; a question is a vector too, and the passages nearest to it are found without a single shared word.
# A rare word weighs more than a common one (a / (a + its share of the text)). The common direction of all passages is removed.
# A passage is kept as 100 small whole numbers: 10 million passages = 1 GB.
# The index: passages are grouped into 4096 cells around their centres; a question reads only the 48 nearest cells.
# New passages (kb/pour.py) get their place among the old ones by the same sum and go into the cell nearest to them;
# passages that were taken back leave their cells (move). The centres stay until the index is made again.
#   python3 -I kb/vec.py data/kb build      passage vectors pv.i8 from the word vectors
#   python3 -I kb/vec.py data/kb index      the cells: cell.f32, cstart.i64, crow.i32, pvc.i8
#   python3 -I kb/vec.py data/kb near слово ...   the nearest words, to look at what was learned
import sys, os, time, ctypes, sqlite3, mmap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import WORD, L
import disk
import turn
A = 1e-3; LAM = 0.7; NC = 4096; DEAD = 0xFFFFFFFF
def unit(x): return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)

def _neighbors(scores, k, tau):
    """Filter before ranking. Preserve the full sort's tie order, including the cutoff."""
    eligible = np.flatnonzero(scores >= tau)
    if 0 <= k and len(eligible) < len(scores):
        # Reserve one place for the word itself and inspect the first excluded
        # score. NumPy's default sort can order equals differently on a subset.
        head = eligible[np.argsort(-scores[eligible])[:k + 2]]
        values = scores[head]
        if not np.any(values[1:] == values[:-1]):
            return head[:k + 1]
    return np.argsort(-scores)[:k + 1]

def whole(d):                                        # the two tables of the word vectors are read as a pair, or not at all: asked by pair(), before it opens them and after
    left = [f for f in ("wv.f32.old", "ng.f32.old") if os.path.lexists(d + "/" + f)]      # the second names of the pair that was there, while a new pair is put in place (kb/vec.c): the two tables may be of two runs
    if os.path.lexists(d + "/ng.f32.new") and not os.path.lexists(d + "/wv.f32.new"): left.append("ng.f32.new")      # the new words took their place and the new pieces did not: so a first pair, with no old one beside, is stopped
    if left: sys.exit(f"{d}: the word vectors are being put in place, or were stopped there (kb/vec.c): {', '.join(left)} left beside them, wv.f32 and ng.f32 may be of two runs and are not read. Run: build/vec {d} mend - it makes the pair whole, or says the vectors must be learned again")
def pair(d):                                         # the two tables, opened and then checked -> (the words, the pieces), each as one row of numbers, read in place as kb/disk.py mm reads
    whole(d); T = []; I = []                         # A check before the opening alone lets a new pair come between the two openings. So: open both, then no second name stands
    for f in ("wv.f32", "ng.f32"):                   # and each name still names the very file that was opened. Then the two files are the pair in place at that moment, and a pair
        with open(d + "/" + f, "rb") as o:           # in place with no second name beside it is whole (kb/vec.c)
            st = os.fstat(o.fileno()); m = np.memmap(o, dtype=np.float32, mode="r") if st.st_size else np.zeros(0, np.float32)
        if len(m) and hasattr(mmap, "MADV_RANDOM"): m._mmap.madvise(mmap.MADV_RANDOM)
        T.append(m); I.append((st.st_dev, st.st_ino))
    whole(d); now = [(st.st_dev, st.st_ino) if st else None for st in (os.stat(d + "/" + f) if os.path.exists(d + "/" + f) else None for f in ("wv.f32", "ng.f32"))]
    if now != I: sys.exit(f"{d}: the word vectors were put in place anew while they were opened: wv.f32 and ng.f32 as opened may be of two runs and are not read. Start again")
    return T
class Vec:
    def __init__(s, d):
        s.d = d; s.words, s.id, s.wt = disk.vocab(d, A); s.V = len(s.words); wv, ng = pair(d)      # number -> word, word -> number, the weight of a word: files read in place (kb/disk.py)
        s.wv = wv.reshape(s.V, -1); s.D = s.wv.shape[1]
        s.ng = ng.reshape(-1, s.D); s.NG = len(s.ng); s._c = {}
        f = d + "/vecmeta.npz"; s.meta = dict(np.load(f)) if os.path.exists(f) else None
        s.pv = np.memmap(d + "/pv.i8", dtype=np.int8, mode="r").reshape(-1, s.D) if os.path.exists(d + "/pv.i8") else None
        s.cell = None
        if os.path.exists(d + "/pvc.i8"):
            s.cell = np.fromfile(d + "/cell.f32", dtype=np.float32).reshape(-1, s.D); s.cstart = np.fromfile(d + "/cstart.i64", dtype=np.int64)
            s.crow = disk.mm(d + "/crow.i32", np.int32); s.pvc = disk.mm(d + "/pvc.i8", np.int8, far=False).reshape(-1, s.D)      # an index every passage left is two empty arrays: nothing is found, nothing fails
        lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "libvs.dylib"); s.lib = ctypes.CDLL(lib) if os.path.exists(lib) else None
    def word(s, w):                                     # a unit vector and a weight; a word never seen is built from its pieces
        w = w.lower(); r = s._c.get(w)
        if r is not None: return r
        i = s.id.get(w)
        if i is not None: r = (unit(np.array(s.wv[i])), float(s.wt[i]))
        else:
            b = "<" + w + ">"; rows = []
            for n in (3, 4, 5):
                for j in range(len(b) - n + 1):
                    if n == len(b): continue
                    h = 2166136261
                    for c in b[j:j + n].encode("utf-8"): h = ((h ^ c) * 16777619) & 0xFFFFFFFF
                    rows.append(h % s.NG)
            r = (unit(np.asarray(s.ng[sorted(rows)]).mean(0)) if rows else np.zeros(s.D, dtype=np.float32), 1.0)
        if len(s._c) >= 20_000: s._c.clear()         # the vectors of the words met are kept to be made once; not without end
        s._c[w] = r; return r
    def text(s, t):                                     # the weighted sum of the words, not yet centred
        v = np.zeros(s.D, dtype=np.float32)
        for w in WORD.findall(t) if isinstance(t, str) else t: x, k = s.word(w); v += k * x
        return v
    def place(s, v):                                    # into the space of the passages: centre, drop the common direction, unit length
        v = unit(v) - s.meta["mu"]; v = v - (v @ s.meta["pc"]) * s.meta["pc"]; return unit(v)
    def near(s, v, k=40, probe=48):                     # v is already placed; returns [(passage, cosine)]
        q = np.round(v * 1000).astype(np.int16); idx = np.zeros(k, dtype=np.int32); sc = np.zeros(k, dtype=np.int32); P = ctypes.c_void_p
        if s.cell is not None and probe:
            cells = np.argsort(-(s.cell @ v))[:probe].astype(np.int32)
            n = s.lib.vs_cells(P(s.pvc.ctypes.data), P(s.cstart.ctypes.data), P(s.crow.ctypes.data), P(cells.ctypes.data), len(cells), s.D, P(q.ctypes.data), k, P(idx.ctypes.data), P(sc.ctypes.data))
            return [(int(idx[i]), float(sc[i]) / 1000 / float(s.meta["scale"])) for i in range(n)]
        art = np.memmap(s.d + "/pass.u32", dtype=np.uint32, mode="r").reshape(-1, 2)[:, 1]; kk = k      # every row is read, and the row of a passage that was taken back is still there: it is no answer.
        while True:                                     # More rows are asked for until k that live are found, or there are no more
            idx = np.zeros(kk, dtype=np.int32); sc = np.zeros(kk, dtype=np.int32); n = s.lib.vs_top(P(s.pv.ctypes.data), ctypes.c_long(len(s.pv)), s.D, P(q.ctypes.data), kk, P(idx.ctypes.data), P(sc.ctypes.data))
            got = [(int(idx[i]), float(sc[i]) / 1000 / float(s.meta["scale"])) for i in range(n) if art[idx[i]] != DEAD]
            if len(got) >= k or n < kk: return got[:k]
            kk *= 2
    @turn.reuse()
    def close(s, w, k=8, tau=0.72, top=300000):          # the common words nearest in meaning to w: [(word, cosine)]
        if not hasattr(s, "_M") or s._top != top:
            s._M = disk.unit_rows(s.d, s.wv, top, unit)
            s._top = top
        x, _ = s.word(w); c = s._M @ x; o = _neighbors(c, k, tau)
        return [(s.words[i], float(c[i])) for i in o if c[i] >= tau and s.words[i] != w.lower()][:k]

def sums(x, st, ln):                                    # the rows of the words of a block, where every passage starts among them and how long it is -> the sum of each passage; a passage of no word is nothing
    sm = np.zeros((len(ln), x.shape[1]), x.dtype); full = ln > 0; sm[full] = np.add.reduceat(x, st[full], axis=0); return sm      # only the passages with words cut the rows: an empty one takes no word from the passage before it
def build(d):
    t0 = time.time(); v = Vec(d); D = v.D; ids = np.memmap(d + "/words.i32", dtype=np.int32, mode="r"); off = np.fromfile(d + "/woff.u64", dtype=np.uint64).astype(np.int64); n = len(off) - 1
    table = np.vstack([unit(np.asarray(v.wv)) * v.wt[:, None], np.zeros((1, D), dtype=np.float32)])      # the last row is the rare word: nothing
    c = sqlite3.connect(d + "/kb.sqlite"); arts = c.execute("select id, label from art").fetchall(); tv = np.zeros((max(a for a, _ in arts) + 2, D), dtype=np.float32)
    for a, t in arts: tv[a] = v.text(t)
    tv = unit(tv); art = np.memmap(d + "/pass.u32", dtype=np.uint32, mode="r").reshape(-1, 2)[:, 1].astype(np.int64); art[art == DEAD] = len(tv) - 1     # a passage that was taken back has no title
    print(f"  titles of {len(arts)} articles as vectors  [{time.time()-t0:.0f}s]", flush=True)
    tmp = np.memmap(d + "/pv.f32", dtype=np.float32, mode="w+", shape=(n, D)); B = 40000
    for p in range(0, n, B):
        q = min(n, p + B); a, b = off[p], off[q]; ln = off[p + 1:q + 1] - off[p:q]
        sm = sums(table[np.asarray(ids[a:b])], off[p:q] - a, ln) if b > a else np.zeros((q - p, D), dtype=np.float32)
        tmp[p:q] = unit(unit(sm) + LAM * tv[art[p:q]])
        if p % 2000000 == 0: print(f"  {p} passages  [{time.time()-t0:.0f}s]", flush=True)
    rs = np.random.RandomState(1); sm = np.asarray(tmp[np.sort(rs.choice(n, min(n, 300000), replace=False))]); mu = sm.mean(0); x = sm - mu
    pc = np.linalg.svd(x[:100000], full_matrices=False)[2][0]; x = unit(x - np.outer(x @ pc, pc)); sd = float(x.std())
    if not sd > 0: os.remove(d + "/pv.f32"); sys.exit(f"build: the {len(sm)} passages of the sample are all one vector, there is no spread to measure them by: nothing is written")
    scale = 127 / (4 * sd)
    np.savez(d + "/vecmeta.npz", mu=mu, pc=pc, scale=np.float32(scale))
    out = np.memmap(d + "/pv.i8", dtype=np.int8, mode="w+", shape=(n, D))
    for p in range(0, n, 200000):
        x = np.asarray(tmp[p:p + 200000]) - mu; x = unit(x - np.outer(x @ pc, pc)); out[p:p + 200000] = np.clip(np.round(x * scale), -127, 127).astype(np.int8)
    out.flush(); del tmp; os.remove(d + "/pv.f32")
    print(f"passage vectors: {n} passages, {D} numbers each, pv.i8 {n*D/1e9:.2f} GB, {time.time()-t0:.0f} s")

def index(d):
    t0 = time.time(); v = Vec(d); n = len(v.pv) if v.pv is not None else 0; rs = np.random.RandomState(2); np_ = os.path.getsize(d + "/pass.u32") // 8
    if n != np_: sys.exit(f"index: pv.i8 holds the vectors of {n} passages and the store has {np_}: passages were poured or lost since the vectors were built, the index would leave them out. Build the vectors again; nothing is written")
    if n < NC: sys.exit(f"index: {n} passages are fewer than the {NC} cells")
    sm = np.asarray(v.pv[np.sort(rs.choice(n, min(n, 400000), replace=False))]).astype(np.float32)
    cen = sm[rs.choice(len(sm), NC, replace=False)].copy()
    for it in range(10):                                # k-means on a sample: a centre is the mean of the passages nearest to it
        own = np.concatenate([np.argmax(sm[i:i + 50000] @ unit(cen).T, axis=1) for i in range(0, len(sm), 50000)])
        s = np.zeros_like(cen); np.add.at(s, own, sm); k = np.bincount(own, minlength=NC); cen = np.where(k[:, None] > 0, s / np.maximum(k, 1)[:, None], cen)
    cen = unit(cen).astype(np.float32); own = np.zeros(n, dtype=np.int32)
    for p in range(0, n, 200000): own[p:p + 200000] = np.argmax(np.asarray(v.pv[p:p + 200000]).astype(np.float32) @ cen.T, axis=1)
    live = np.memmap(d + "/pass.u32", dtype=np.uint32, mode="r").reshape(-1, 2)[:n, 1] != DEAD          # a passage that was taken back stands in no cell
    if not live.any(): sys.exit(f"index: all the {n} passages were taken back, there is nothing to index: nothing is written")
    order = np.argsort(own, kind="stable").astype(np.int32); order = order[live[order]]; start = np.zeros(NC + 1, dtype=np.int64); start[1:] = np.cumsum(np.bincount(own[live], minlength=NC))
    out = np.memmap(d + "/pvc.i8", dtype=np.int8, mode="w+", shape=(len(order), v.D))
    for p in range(0, len(order), 500000): out[p:p + 500000] = v.pv[order[p:p + 500000]]
    out.flush(); cen.tofile(d + "/cell.f32"); start.tofile(d + "/cstart.i64"); order.tofile(d + "/crow.i32"); sz = np.diff(start)
    print(f"index: {NC} cells, a cell holds {sz.mean():.0f} passages (the largest {sz.max()}), {time.time()-t0:.0f} s")

def move(d, fresh, dead):                               # fresh: [(passage, thing, its words)], in the order of the passages; dead: the passages taken back
    v = Vec(d); D = v.D; sc = float(v.meta["scale"]); c = sqlite3.connect(d + "/kb.sqlite"); tv = {}; rows = np.zeros((len(fresh), D), dtype=np.int8); gone = set(dead)
    n = os.path.getsize(d + "/pv.i8") // D if os.path.exists(d + "/pv.i8") else None
    if n is not None and len(fresh) and fresh[0][0] != n: sys.exit(f"pv.i8 holds {n} passages and the first new one is {fresh[0][0]}: build the vectors again")      # said before anything is put in place
    for i, (p, a, body) in enumerate(fresh):            # the place of a new passage, as build makes it: its words and the name of its thing
        if p in gone: continue                          # added and taken back at once, maybe with its thing: it has no name to look up and stands in no cell; its row stays nothing
        if a not in tv: tv[a] = unit(v.text(c.execute("select label from art where id = ?", (a,)).fetchone()[0]))
        rows[i] = np.clip(np.round(v.place(unit(v.text(body)) + LAM * tv[a]) * sc), -127, 127)
    cen = v.cell; start = v.cstart.copy(); crow = np.array(v.crow); pvc = np.array(v.pvc); del v
    if len(dead):
        keep = ~np.isin(crow, np.asarray(dead, dtype=np.int32)); own = np.repeat(np.arange(len(cen)), np.diff(start))[keep]
        crow = crow[keep]; pvc = pvc[keep]; start[1:] = np.cumsum(np.bincount(own, minlength=len(cen)))
    if len(fresh):
        own = np.argmax(rows.astype(np.float32) @ cen.T, axis=1); o = np.argsort(own, kind="stable")
        o = o[np.array([fresh[i][0] not in gone for i in o], dtype=bool)]; at = start[own[o] + 1]      # a new row stands at the end of its cell; one added and taken back at once stands in none
        crow = np.insert(crow, at, np.array([fresh[i][0] for i in o], dtype=np.int32)); pvc = np.insert(pvc, at, rows[o], axis=0); start[1:] += np.cumsum(np.bincount(own[o], minlength=len(cen)))
    for name, x in (("crow.i32", crow), ("pvc.i8", pvc), ("cstart.i64", start)): x.tofile(d + "/" + name + ".new")
    for name in ("crow.i32", "pvc.i8", "cstart.i64"): os.replace(d + "/" + name + ".new", d + "/" + name)
    if n is not None:                                   # the same vectors in the order of the passages: the index is made of them
        if len(fresh):
            with open(d + "/pv.i8", "ab") as f: rows.tofile(f)
        if len(dead): pv = np.memmap(d + "/pv.i8", dtype=np.int8, mode="r+").reshape(-1, D); pv[[p for p in dead if p < len(pv)]] = 0; pv.flush()

if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2 or a[1] not in ("build", "index", "near") or (len(a) > 2) != (a[1] == "near"): sys.exit("usage: vec.py data/kb build | index | near WORD ...")      # the arguments first: an unknown word opens nothing
    if not os.path.isdir(a[0]): sys.exit(f"{a[1]}: not there: {a[0]}; nothing is opened, nothing is written")
    d, cmd = a[:2]
    if cmd == "build": build(d)
    elif cmd == "index": index(d)
    elif cmd == "near":
        v = Vec(d); M = unit(np.asarray(v.wv[:300000]))
        for w in sys.argv[3:]:
            x, _ = v.word(w); o = np.argsort(-(M @ x))[:12]; print(f"{w}{'' if w.lower() in v.id else ' ' + L.T['unseen']}: " + ", ".join(f"{v.words[i]} {M[i] @ x:.2f}" for i in o if v.words[i] != w.lower()))
