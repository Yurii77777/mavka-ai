# eval.py - how much does the store on disk add to the small network, on articles the store has never seen?
# Three predictors of the next token are mixed: the network, the memory at the longest context found in the store,
# and the memory at the longest context found at least 8 times.
#   table gate: one weight of the memory per (length of the match, how often it was seen) - as in nn/mem.py
#   learned gate: a tiny model (a few hundred numbers) reads the same signs plus how sure the network is,
#                 and gives the three weights for this very token
# Both gates are fitted on the first half of the test tokens and reported on the second half.
# usage: python3 -I kb/eval.py data/tok.json data/nn-6m.safetensors data/kb/heldout.txt <tok.u16> <sa.u32> [test tokens=300000]
import sys, os, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mlx.core as mx, mlx.nn as nn
from common import Tok
from net import load_net, Mem, CTX
tokp, wpath, heldp, storep, sap = sys.argv[1:6]; NT = int(sys.argv[6]) if len(sys.argv) > 6 else 300000
tk = Tok(tokp); V = len(tk.vocab); model = load_net(V, wpath); t0 = time.time()
seq = []; nbytes = 0
for line in open(heldp, encoding="utf-8"):
    seq += tk.encode(line.rstrip("\n")) + [1]; nbytes += len(line.encode("utf-8"))
    if len(seq) > NT: break
NT = min(NT, len(seq) - 1); bpt = nbytes / len(seq); te = np.array(seq[:NT + 1], dtype=np.int64); nwin = NT // CTX; NT = nwin * CTX
pn = np.zeros(NT); pmax = np.zeros(NT); ent = np.zeros(NT)
for i in range(0, nwin, 64):
    w = np.stack([te[j * CTX:j * CTX + CTX + 1] for j in range(i, min(i + 64, nwin))])
    lp = nn.log_softmax(model(mx.array(w[:, :-1])), axis=-1)
    g = mx.take_along_axis(lp, mx.array(w[:, 1:])[..., None], axis=-1)[..., 0]
    a = i * CTX; b = a + g.size
    pn[a:b] = np.exp(np.array(g).reshape(-1)); pmax[a:b] = np.exp(np.array(lp.max(axis=-1)).reshape(-1)); ent[a:b] = np.array(-(mx.exp(lp) * lp).sum(axis=-1)).reshape(-1)
unk = te[1:NT + 1] == 0
print(f"test: {NT} tokens of held-out articles, {bpt:.2f} bytes/token; network alone {-np.log(pn).mean():.3f} nats/token = {-np.log(pn).mean()/math.log(2)/bpt:.3f} bits/byte  [{time.time()-t0:.0f}s]", flush=True)
mem = Mem(storep, sap); t1 = time.time()
sc = mem.score(te[:NT + 1].astype(np.uint16))[1:NT + 1]          # row i: context = tokens before te[i+1], target te[i+1]
dt = time.time() - t1
k1, n1, c1, k2, n2, c2 = (sc[:, j].astype(np.float64) for j in range(6))
p1 = np.where(n1 > 0, c1 / np.maximum(n1, 1), 0) * (k1 > 0); p2 = np.where(n2 > 0, c2 / np.maximum(n2, 1), 0)
print(f"store: {mem.n/1e6:.0f}M tokens; memory answered {NT} questions in {dt:.1f}s ({dt/NT*1e6:.0f} microseconds each)")
print(f"  mean length of the longest match {k1.mean():.2f} tokens; the true token is among what the memory saw next in {(c1>0).mean()*100:.1f}% of positions")
half = NT // 2; A = np.arange(NT) < half; Bm = ~A
# table gate
nb = np.minimum(np.log2(np.maximum(n1, 1)).astype(np.int64), 6); cell = k1.astype(np.int64) * 7 + nb; lam = {}
for c in np.unique(cell):
    m = A & (cell == c)
    if m.sum() < 50 or c < 7: lam[c] = 0.0; continue
    l = 0.3
    for _ in range(30): r = l * p1[m] / (l * p1[m] + (1 - l) * pn[m] + 1e-30); l = min(max(r.mean(), 1e-4), 0.98)
    lam[c] = l
lv = np.array([lam.get(c, 0.0) for c in cell]); mixA = (1 - lv) * pn + lv * p1
# learned gate: softmax over 3 experts from one-hot signs
def onehot(x, n): o = np.zeros((len(x), n)); o[np.arange(len(x)), np.clip(x, 0, n - 1).astype(np.int64)] = 1; return o
F = np.concatenate([onehot(k1, 17), onehot(np.log2(np.maximum(n1, 1)), 12), onehot(k2, 17), onehot(np.log2(np.maximum(n2, 1)) / 2, 12),
                    onehot(pmax * 10, 11), onehot(ent, 9), np.ones((NT, 1))], axis=1)
E = np.stack([pn, p1, p2], axis=1) + 1e-12; W = np.zeros((F.shape[1], 3)); W[-1] = [2.0, 0.0, 0.0]
m_ = np.zeros_like(W); v_ = np.zeros_like(W)
def gate(Fx): z = Fx @ W; z -= z.max(axis=1, keepdims=True); e = np.exp(z); return e / e.sum(axis=1, keepdims=True)
for it in range(1, 401):
    g = gate(F[A]); mix = (g * E[A]).sum(axis=1, keepdims=True); grad = F[A].T @ (g * (E[A] / mix - 1)) / A.sum() - 1e-4 * W
    m_ = 0.9 * m_ + 0.1 * grad; v_ = 0.999 * v_ + 0.001 * grad * grad
    W += 0.05 * (m_ / (1 - 0.9 ** it)) / (np.sqrt(v_ / (1 - 0.999 ** it)) + 1e-8)
G = gate(F); mixB = (G * E).sum(axis=1)
np.save(os.path.dirname(storep) + "/gate.npy", W)
def rep(name, p):
    a = -np.log(pn[Bm]).mean(); b = -np.log(p[Bm]).mean()
    print(f"  {name}: {b:.3f} nats/token = {b/math.log(2)/bpt:.3f} bits/byte; gain over the network {(a-b)/a*100:.1f}%")
print(f"second half ({Bm.sum()} tokens):"); rep("network alone      ", pn); rep("network + table gate", mixA); rep("network + learned gate", mixB)
print(f"  learned gate, mean weights: network {G[Bm,0].mean():.2f}, longest match {G[Bm,1].mean():.2f}, match seen 8+ times {G[Bm,2].mean():.2f}")
for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 9), (9, 13), (13, 17)):
    m = Bm & (k1 >= lo) & (k1 < hi)
    if m.sum(): print(f"  longest match {lo}..{hi-1}: {m.sum()/Bm.sum()*100:5.1f}% of tokens, network {-np.log(pn[m]).mean():.2f} -> mix {-np.log(mixB[m]).mean():.2f} nats, weight of memory {1-G[m,0].mean():.2f}")
