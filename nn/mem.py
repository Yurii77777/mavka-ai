# mem.py - does an exact lookup memory add anything to the trained network?
# The memory: for every position of the training tokens, the hash of its last k tokens (k = 1..K), sorted.
# A query finds every training position with the same last k tokens and counts what came next.
# The mix: p = (1 - lam) * p_network + lam * p_memory, with lam fitted per (longest matching k, number of matches)
# on the first half of the test slice and reported on the second half.
# usage: python3 -I nn/mem.py data/tok <weights.safetensors> [test tokens, default 200000]
import sys, math, time
import numpy as np
import mlx.core as mx, mlx.nn as nn
mx.set_default_device(mx.cpu)
tokp, wpath = sys.argv[1], sys.argv[2]; NT = int(sys.argv[3]) if len(sys.argv) > 3 else 200000
D, L, CTX, H, K = 256, 6, 64, 4, 8
import json
V = len(json.load(open(tokp + ".json", encoding="utf-8"))["vocab"])
class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.l1 = nn.LayerNorm(D); s.att = nn.MultiHeadAttention(D, H); s.l2 = nn.LayerNorm(D)
        s.f1 = nn.Linear(D, 4 * D); s.f2 = nn.Linear(4 * D, D)
    def __call__(s, x, m):
        h = s.l1(x); x = x + s.att(h, h, h, m); return x + s.f2(nn.gelu(s.f1(s.l2(x))))
class LM(nn.Module):
    def __init__(s):
        super().__init__(); s.emb = nn.Embedding(V, D); s.pos = nn.Embedding(CTX, D)
        s.blocks = [Block() for _ in range(L)]; s.ln = nn.LayerNorm(D)
    def __call__(s, x):
        T = x.shape[1]; m = nn.MultiHeadAttention.create_additive_causal_mask(T)
        h = s.emb(x) + s.pos(mx.arange(T))
        for b in s.blocks: h = b(h, m)
        return s.ln(h) @ s.emb.weight.T
model = LM(); model.load_weights(wpath)
tr = np.fromfile(tokp + ".train.u16", dtype=np.uint16).astype(np.int64)
te = np.fromfile(tokp + ".test.u16", dtype=np.uint16).astype(np.int64)[:NT + 1]
t0 = time.time()
# network: probability of the true next token, in windows of CTX tokens (the same windows as train.py evaluates)
pn = np.zeros(NT); nwin = NT // CTX; NT = nwin * CTX
for i in range(0, nwin, 64):
    w = np.stack([te[j * CTX:j * CTX + CTX + 1] for j in range(i, min(i + 64, nwin))])
    lp = nn.log_softmax(model(mx.array(w[:, :-1])), axis=-1)
    y = mx.array(w[:, 1:])
    g = mx.take_along_axis(lp, y[..., None], axis=-1)[..., 0]
    pn[i * CTX:i * CTX + g.size] = np.exp(np.array(g).reshape(-1))
pn = pn[:NT]; tgt = np.concatenate([w_ for w_ in [te[j * CTX + 1:j * CTX + CTX + 1] for j in range(nwin)]])
print(f"network alone on {NT} test tokens: {-np.log(pn).mean():.3f} nats/token  [{time.time()-t0:.0f}s]", flush=True)
# memory: rolling hash of the last k tokens before each position
M = np.uint64(0x9E3779B97F4A7C15)
def ctx_hash(a, k):                       # h[i] = hash of a[i-k .. i-1], valid for i >= k
    h = np.zeros(len(a), dtype=np.uint64)
    for j in range(1, k + 1):
        s = np.zeros(len(a), dtype=np.uint64); s[j:] = a[:-j].astype(np.uint64) + np.uint64(1)
        h = (h ^ s) * M; h ^= h >> np.uint64(29)
    return h
pos = np.arange(nwin * CTX) + 1          # te index of each target token
best_k = np.zeros(NT, dtype=np.int64); best_n = np.zeros(NT, dtype=np.int64); pm = np.zeros(NT)
for k in range(1, K + 1):
    ht = ctx_hash(tr, k)[k:]; nxt = tr[k:]
    order = np.argsort(ht, kind="stable"); hs = ht[order]; ns = nxt[order]
    hq = ctx_hash(te, k)[pos]; ok = pos >= k
    lo = np.searchsorted(hs, hq, "left"); hi = np.searchsorted(hs, hq, "right")
    n = (hi - lo) * ok
    # how many of the matches continue with the true token: sort (hash, next) pairs and search the pair
    key = hs * M + ns.astype(np.uint64); ks = np.sort(key); kq = hq * M + tgt.astype(np.uint64)
    c = (np.searchsorted(ks, kq, "right") - np.searchsorted(ks, kq, "left")) * ok
    hit = n > 0
    best_k[hit] = k; best_n[hit] = n[hit]; pm[hit] = c[hit] / n[hit]
    print(f"  k={k}: {hit.mean()*100:5.1f}% of positions have a match; memory is right with p>0 in {(c[hit]>0).mean()*100:5.1f}% of them  [{time.time()-t0:.0f}s]", flush=True)
# mix weights per (k, bucket of n), fitted by EM on the first half, reported on the second half
nb = np.minimum(np.log2(np.maximum(best_n, 1)).astype(np.int64), 6); cell = best_k * 7 + nb
half = NT // 2; A = np.arange(NT) < half; lam = {}
for c in np.unique(cell):
    m = A & (cell == c)
    if m.sum() < 50 or c < 7: lam[c] = 0.0; continue
    l = 0.3
    for _ in range(30):
        r = l * pm[m] / (l * pm[m] + (1 - l) * pn[m] + 1e-30); l = min(max(r.mean(), 1e-4), 0.98)
    lam[c] = l
lv = np.array([lam[c] for c in cell]); mix = (1 - lv) * pn + lv * pm
Bm = ~A
a, b = -np.log(pn[Bm]).mean(), -np.log(mix[Bm]).mean()
print(f"second half ({Bm.sum()} tokens): network {a:.3f} nats/token, network + memory {b:.3f} nats/token, gain {(a-b)/a*100:.1f}%")
print(f"  in bits/byte (5.77 bytes/token): {a/math.log(2)/5.77:.3f} -> {b/math.log(2)/5.77:.3f}")
for k in range(1, K + 1):
    m = Bm & (best_k == k)
    if m.sum(): print(f"  longest match k={k}: {m.mean()/Bm.mean()*100:5.1f}% of tokens, network {-np.log(pn[m]).mean():.2f} -> mix {-np.log(mix[m]).mean():.2f} nats, mean weight of memory {lv[m].mean():.2f}")
