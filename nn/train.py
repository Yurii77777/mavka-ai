# train.py - a small token-level transformer trained from scratch on the CPU only (MLX, cpu device).
# usage: python3 -I nn/train.py data/tok <seconds> <weights.safetensors> [d] [layers] [ctx] [batch]
# sample: python3 -I nn/train.py data/tok 0 <weights> d layers ctx batch -- "prompt" ...
import sys, time, math, json, re, os
TEMP = float(os.environ.get("TEMP", "0.7")); TOPK = int(os.environ.get("TOPK", "40"))   # sampling: temperature and top-k
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten
mx.set_default_device(mx.cpu)
args = sys.argv[1:]; prompts = []
if "--" in args: i = args.index("--"); args, prompts = args[:i], args[i + 1:]
tokp, secs, wpath = args[0], float(args[1]), args[2]
D, L, CTX, B = (int(x) for x in (args[3:7] + ["256", "6", "64", "64"][len(args) - 3:]))
H = 4
meta = json.load(open(tokp + ".json", encoding="utf-8")); vocab = meta["vocab"]; V = len(vocab)
def load(p):
    b = mx.array(memoryview(open(p, "rb").read())).astype(mx.int32); return b[0::2] + b[1::2] * 256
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
        return s.ln(h) @ s.emb.weight.T                      # the output layer shares the embedding table
model = LM(); mx.eval(model.parameters())
if os.environ.get("INIT"): model.load_weights(os.environ["INIT"])            # start from trained weights instead of a blank sheet
nparam = sum(v.size for _, v in tree_flatten(model.parameters()))
def evaluate(te, nbytes):
    nll = 0.0; cnt = 0
    for i in range(0, te.shape[0] - CTX - 1, CTX * 32):
        xs = [te[j:j + CTX + 1] for j in range(i, min(i + CTX * 32, te.shape[0] - CTX - 1), CTX)]
        w = mx.stack(xs); l = nn.losses.cross_entropy(model(w[:, :-1]), w[:, 1:]); nll += l.sum().item(); cnt += l.size
    return nll / cnt, nll / cnt / math.log(2) * te.shape[0] / nbytes
if secs > 0:
    tr = load(tokp + ".train.u16"); N = tr.shape[0]
    def loss_fn(m, x, y): return nn.losses.cross_entropy(m(x), y).mean()
    vg = nn.value_and_grad(model, loss_fn); opt = optim.AdamW(learning_rate=1e-3, weight_decay=0.01)
    ar = mx.arange(CTX + 1); t0 = time.time(); step = 0; last = t0; saved = t0; PEAK = 1.5e-3
    print(f"model: {nparam/1e6:.2f}M params, {L} layers, d={D}, ctx={CTX} tokens, batch {B}; vocab {V}; train {N/1e6:.2f}M tokens", flush=True)
    while True:
        el = time.time() - t0
        if el >= secs: break
        opt.learning_rate = PEAK * min(1.0, (step + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * el / secs)))
        idx = mx.random.randint(0, N - CTX - 2, (B, 1)); w = tr[idx + ar]
        loss, g = vg(model, w[:, :-1], w[:, 1:]); opt.update(model, g); mx.eval(model.parameters(), opt.state, loss); step += 1
        if time.time() - last > 60:
            last = time.time(); print(f"  {last-t0:5.0f}s step {step} epochs {step*B*CTX/N:.2f} loss {loss.item():.3f} nats/token, {step*B*CTX/(last-t0):.0f} tokens/s", flush=True)
        if time.time() - saved > 600: saved = time.time(); model.save_weights(wpath)
    model.save_weights(wpath)
    print(f"trained {time.time()-t0:.0f}s, {step} steps, {step*B*CTX/N:.2f} epochs", flush=True)
else:
    model.load_weights(wpath)
te = load(tokp + ".test.u16")[:120000 if secs and secs < 120 else None]
import os
nb = os.path.getsize(sys.argv[1].rsplit("/", 1)[0] + "/test.txt") if te.shape[0] > 120000 else None
if nb:
    nats, bpb = evaluate(te, nb); print(f"test: {nats:.3f} nats/token, perplexity {math.exp(nats):.1f}, {bpb:.3f} bits/byte", flush=True)
else:
    nats, _ = evaluate(te, 1); print(f"test (first 120K tokens): {nats:.3f} nats/token, perplexity {math.exp(nats):.1f}, about {nats/math.log(2)/5.77:.3f} bits/byte", flush=True)
ids = {t: i for i, t in enumerate(vocab)}; rank = {tuple(m): i for i, m in enumerate(meta["merges"])}
def encode(text):
    out = []
    for p in re.findall(r" ?\w+|[^\w]", text):
        w = [ch if ch in ids else "�" for ch in p]
        while len(w) > 1:
            best = min(zip(w, w[1:]), key=lambda q: rank.get(q, 1 << 30))
            if best not in rank: break
            a, b = best; j = 0; nw = []
            while j < len(w):
                if j + 1 < len(w) and w[j] == a and w[j + 1] == b: nw.append(a + b); j += 2
                else: nw.append(w[j]); j += 1
            w = nw
        out += [ids[s] for s in w]
    return out
mx.random.seed(7)
for pr in prompts:
    seq = [1] + encode(pr); t0 = time.time(); n0 = len(seq)
    while len(seq) - n0 < 60:
        lg = model(mx.array([seq[-CTX:]]))[0, -1] / TEMP
        kth = mx.sort(lg)[-TOPK]; lg = mx.where(lg < kth, -1e9, lg)
        t = int(mx.random.categorical(lg).item())
        if t == 1: break
        seq.append(t)
    print("> " + "".join(vocab[t] for t in seq[1:]) + f"   [{(len(seq)-n0)/(time.time()-t0):.0f} tokens/s]", flush=True)
