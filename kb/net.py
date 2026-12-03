# net.py - the small network from nn/train.py (6.3M parameters), loaded for use; and the memory library.
import ctypes, os
import numpy as np
import mlx.core as mx, mlx.nn as nn
mx.set_default_device(mx.cpu)
D, L, CTX, H = 256, 6, 64, 4
class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.l1 = nn.LayerNorm(D); s.att = nn.MultiHeadAttention(D, H); s.l2 = nn.LayerNorm(D)
        s.f1 = nn.Linear(D, 4 * D); s.f2 = nn.Linear(4 * D, D)
    def __call__(s, x, m):
        h = s.l1(x); x = x + s.att(h, h, h, m); return x + s.f2(nn.gelu(s.f1(s.l2(x))))
class LM(nn.Module):
    def __init__(s, V):
        super().__init__(); s.emb = nn.Embedding(V, D); s.pos = nn.Embedding(CTX, D)
        s.blocks = [Block() for _ in range(L)]; s.ln = nn.LayerNorm(D)
    def __call__(s, x):
        T = x.shape[1]; m = nn.MultiHeadAttention.create_additive_causal_mask(T)
        h = s.emb(x) + s.pos(mx.arange(T))
        for b in s.blocks: h = b(h, m)
        return s.ln(h) @ s.emb.weight.T
def load_net(V, wpath):
    m = LM(V); m.load_weights(wpath); return m
def next_probs(model, seq):                       # the network's distribution for the token after seq
    return np.array(mx.softmax(model(mx.array([seq[-CTX:]]))[0, -1]))

class Mem:
    def __init__(s, tok, sa):
        s.lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "libmem.dylib"))
        s.lib.mem_open.restype = ctypes.c_long; s.lib.mem_find.restype = ctypes.c_uint64
        s.n = s.lib.mem_open(tok.encode(), sa.encode())
        if s.n < 0: raise SystemExit(f"cannot open the store {tok} / {sa}")
    def score(s, seq, K=16, need=8):
        seq = np.ascontiguousarray(seq, dtype=np.uint16); out = np.zeros((len(seq), 6), dtype=np.int32)
        s.lib.mem_score(seq.ctypes.data_as(ctypes.c_void_p), ctypes.c_long(len(seq)), K, ctypes.c_uint64(need), None, out.ctypes.data_as(ctypes.c_void_p))
        return out
    def next(s, ctx, K=16, need=1, mx_=4096):
        ctx = np.ascontiguousarray(ctx[-64:], dtype=np.uint16); toks = np.zeros(mx_, dtype=np.uint16); cnts = np.zeros(mx_, dtype=np.uint32)
        k = ctypes.c_int(); first = ctypes.c_uint64()
        m = s.lib.mem_next(ctx.ctypes.data_as(ctypes.c_void_p), len(ctx), K, ctypes.c_uint64(need), toks.ctypes.data_as(ctypes.c_void_p),
                           cnts.ctypes.data_as(ctypes.c_void_p), mx_, ctypes.byref(k), ctypes.byref(first))
        return k.value, toks[:m], cnts[:m], first.value
    def find(s, pat, mx_=16):
        pat = np.ascontiguousarray(pat, dtype=np.uint16); out = np.zeros(mx_, dtype=np.uint32)
        n = s.lib.mem_find(pat.ctypes.data_as(ctypes.c_void_p), len(pat), out.ctypes.data_as(ctypes.c_void_p), mx_)
        return n, out[:min(n, mx_)]
