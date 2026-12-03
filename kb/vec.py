# vec.py - meaning as a place in space. A word is a vector (kb/vec.c); a passage is the weighted sum of its words plus the
# title of its article; a question is a vector too, and the passages nearest to it are found without a single shared word.
# A rare word weighs more than a common one (a / (a + its share of the text)). The common direction of all passages is removed.
# A passage is kept as 100 small whole numbers: 10 million passages = 1 GB.
# The index: passages are grouped into 4096 cells around their centres; a question reads only the 48 nearest cells.
#   python3 -I kb/vec.py data/kb build      passage vectors pv.i8 from the word vectors
#   python3 -I kb/vec.py data/kb index      the cells: cell.f32, cstart.i64, crow.i32, pvc.i8
#   python3 -I kb/vec.py data/kb near слово ...   the nearest words, to look at what was learned
import sys, os, time, ctypes, sqlite3
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import WORD
A = 1e-3; LAM = 0.7; NC = 4096
def unit(x): return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)
class Vec:
    def __init__(s, d):
        s.d = d; ws = []; cn = []
        for l in open(d + "/vocab.tsv", encoding="utf-8"):
            w, c = l.rstrip("\n").split("\t"); ws.append(w); cn.append(int(c))
        s.words = ws; s.id = {w: i for i, w in enumerate(ws)}; s.V = len(ws); cn = np.array(cn, dtype=np.float64); s.wt = (A / (A + cn / cn.sum())).astype(np.float32)
        s.wv = np.memmap(d + "/wv.f32", dtype=np.float32, mode="r").reshape(s.V, -1); s.D = s.wv.shape[1]
        s.ng = np.memmap(d + "/ng.f32", dtype=np.float32, mode="r").reshape(-1, s.D); s.NG = len(s.ng); s._c = {}
        f = d + "/vecmeta.npz"; s.meta = dict(np.load(f)) if os.path.exists(f) else None
        s.pv = np.memmap(d + "/pv.i8", dtype=np.int8, mode="r").reshape(-1, s.D) if os.path.exists(d + "/pv.i8") else None
        s.cell = None
        if os.path.exists(d + "/pvc.i8"):
            s.cell = np.fromfile(d + "/cell.f32", dtype=np.float32).reshape(-1, s.D); s.cstart = np.fromfile(d + "/cstart.i64", dtype=np.int64)
            s.crow = np.memmap(d + "/crow.i32", dtype=np.int32, mode="r"); s.pvc = np.memmap(d + "/pvc.i8", dtype=np.int8, mode="r").reshape(-1, s.D)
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
        if len(s._c) < 200000: s._c[w] = r
        return r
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
        else: n = s.lib.vs_top(P(s.pv.ctypes.data), ctypes.c_long(len(s.pv)), s.D, P(q.ctypes.data), k, P(idx.ctypes.data), P(sc.ctypes.data))
        return [(int(idx[i]), float(sc[i]) / 1000 / float(s.meta["scale"])) for i in range(n)]
    def close(s, w, k=8, tau=0.72, top=300000):          # the common words nearest in meaning to w: [(word, cosine)]
        if not hasattr(s, "_M"): s._M = unit(np.asarray(s.wv[:top]))
        x, _ = s.word(w); c = s._M @ x; o = np.argsort(-c)[:k + 1]
        return [(s.words[i], float(c[i])) for i in o if c[i] >= tau and s.words[i] != w.lower()][:k]
    def cos(s, a, b): return float(unit(a) @ unit(b))

def build(d):
    t0 = time.time(); v = Vec(d); D = v.D; ids = np.memmap(d + "/words.i32", dtype=np.int32, mode="r"); off = np.fromfile(d + "/woff.u64", dtype=np.uint64).astype(np.int64); n = len(off) - 1
    table = np.vstack([unit(np.asarray(v.wv)) * v.wt[:, None], np.zeros((1, D), dtype=np.float32)])      # the last row is the rare word: nothing
    c = sqlite3.connect(d + "/kb.sqlite"); arts = c.execute("select id, title from art").fetchall(); tv = np.zeros((max(a for a, _ in arts) + 1, D), dtype=np.float32)
    for a, t in arts: tv[a] = v.text(t.split(" (")[0])
    tv = unit(tv); art = np.memmap(d + "/pass.u32", dtype=np.uint32, mode="r").reshape(-1, 2)[:, 1].astype(np.int64)
    print(f"  titles of {len(arts)} articles as vectors  [{time.time()-t0:.0f}s]", flush=True)
    tmp = np.memmap(d + "/pv.f32", dtype=np.float32, mode="w+", shape=(n, D)); B = 40000
    for p in range(0, n, B):
        q = min(n, p + B); a, b = off[p], off[q]; ln = off[p + 1:q + 1] - off[p:q]
        if b > a:
            x = table[np.asarray(ids[a:b])]; sm = np.add.reduceat(x, np.minimum(off[p:q] - a, b - a - 1), axis=0); sm[ln == 0] = 0
        else: sm = np.zeros((q - p, D), dtype=np.float32)
        tmp[p:q] = unit(unit(sm) + LAM * tv[art[p:q]])
        if p % 2000000 == 0: print(f"  {p} passages  [{time.time()-t0:.0f}s]", flush=True)
    rs = np.random.RandomState(1); sm = np.asarray(tmp[np.sort(rs.choice(n, 300000, replace=False))]); mu = sm.mean(0); x = sm - mu
    pc = np.linalg.svd(x[:100000], full_matrices=False)[2][0]; x = unit(x - np.outer(x @ pc, pc)); scale = 127 / (4 * x.std())
    np.savez(d + "/vecmeta.npz", mu=mu, pc=pc, scale=np.float32(scale))
    out = np.memmap(d + "/pv.i8", dtype=np.int8, mode="w+", shape=(n, D))
    for p in range(0, n, 200000):
        x = np.asarray(tmp[p:p + 200000]) - mu; x = unit(x - np.outer(x @ pc, pc)); out[p:p + 200000] = np.clip(np.round(x * scale), -127, 127).astype(np.int8)
    out.flush(); del tmp; os.remove(d + "/pv.f32")
    print(f"passage vectors: {n} passages, {D} numbers each, pv.i8 {n*D/1e9:.2f} GB, {time.time()-t0:.0f} s")

def index(d):
    t0 = time.time(); v = Vec(d); n = len(v.pv); rs = np.random.RandomState(2); sm = np.asarray(v.pv[np.sort(rs.choice(n, 400000, replace=False))]).astype(np.float32)
    cen = sm[rs.choice(len(sm), NC, replace=False)].copy()
    for it in range(10):                                # k-means on a sample: a centre is the mean of the passages nearest to it
        own = np.concatenate([np.argmax(sm[i:i + 50000] @ unit(cen).T, axis=1) for i in range(0, len(sm), 50000)])
        s = np.zeros_like(cen); np.add.at(s, own, sm); k = np.bincount(own, minlength=NC); cen = np.where(k[:, None] > 0, s / np.maximum(k, 1)[:, None], cen)
    cen = unit(cen).astype(np.float32); own = np.zeros(n, dtype=np.int32)
    for p in range(0, n, 200000): own[p:p + 200000] = np.argmax(np.asarray(v.pv[p:p + 200000]).astype(np.float32) @ cen.T, axis=1)
    order = np.argsort(own, kind="stable").astype(np.int32); start = np.zeros(NC + 1, dtype=np.int64); start[1:] = np.cumsum(np.bincount(own, minlength=NC))
    out = np.memmap(d + "/pvc.i8", dtype=np.int8, mode="w+", shape=(n, v.D))
    for p in range(0, n, 500000): out[p:p + 500000] = v.pv[order[p:p + 500000]]
    out.flush(); cen.tofile(d + "/cell.f32"); start.tofile(d + "/cstart.i64"); order.tofile(d + "/crow.i32"); sz = np.diff(start)
    print(f"index: {NC} cells, a cell holds {sz.mean():.0f} passages (the largest {sz.max()}), {time.time()-t0:.0f} s")

if __name__ == "__main__":
    d, cmd = sys.argv[1:3]
    if cmd == "build": build(d)
    elif cmd == "index": index(d)
    elif cmd == "near":
        v = Vec(d); M = unit(np.asarray(v.wv[:300000]))
        for w in sys.argv[3:]:
            x, _ = v.word(w); o = np.argsort(-(M @ x))[:12]; print(f"{w}{'' if w.lower() in v.id else ' (не бачене)'}: " + ", ".join(f"{v.words[i]} {M[i] @ x:.2f}" for i in o if v.words[i] != w.lower()))
