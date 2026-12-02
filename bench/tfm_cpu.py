# A small byte-level transformer baseline, trained on the CPU only (MLX with the cpu device), for a fixed wall-clock time.
import sys, time, math
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
mx.set_default_device(mx.cpu)
train_path, test_path, secs = sys.argv[1], sys.argv[2], float(sys.argv[3])
D, H, L, CTX, B = 192, 4, 4, 128, 32
def load(p, limit=None):
    b = open(p, 'rb').read()
    if limit: b = b[:limit]
    return mx.array(memoryview(b)).astype(mx.int32)
tr, te = load(train_path), load(test_path, 300_000)
class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.l1 = nn.LayerNorm(D); s.att = nn.MultiHeadAttention(D, H); s.l2 = nn.LayerNorm(D)
        s.f1 = nn.Linear(D, 4 * D); s.f2 = nn.Linear(4 * D, D)
    def __call__(s, x, m):
        h = s.l1(x); x = x + s.att(h, h, h, m); return x + s.f2(nn.gelu(s.f1(s.l2(x))))
class LM(nn.Module):
    def __init__(s):
        super().__init__(); s.emb = nn.Embedding(256, D); s.pos = nn.Embedding(CTX, D)
        s.blocks = [Block() for _ in range(L)]; s.ln = nn.LayerNorm(D); s.out = nn.Linear(D, 256)
    def __call__(s, x):
        T = x.shape[1]; m = nn.MultiHeadAttention.create_additive_causal_mask(T)
        h = s.emb(x) + s.pos(mx.arange(T))
        for b in s.blocks: h = b(h, m)
        return s.out(s.ln(h))
model = LM(); mx.eval(model.parameters())
nparam = sum(v.size for _, v in __import__('mlx.utils', fromlist=['tree_flatten']).tree_flatten(model.parameters()))
def loss_fn(m, x, y): return nn.losses.cross_entropy(m(x), y).mean()
vg = nn.value_and_grad(model, loss_fn)
opt = optim.AdamW(learning_rate=1e-3, weight_decay=0.01)
ar = mx.arange(CTX + 1); N = tr.shape[0]
t0 = time.time(); step = 0; seen = 0; last = t0
while time.time() - t0 < secs:
    lr = 1e-3 * min(1.0, (step + 1) / 100); opt.learning_rate = lr
    idx = mx.random.randint(0, N - CTX - 2, (B, 1)); w = tr[idx + ar]
    loss, g = vg(model, w[:, :-1], w[:, 1:]); opt.update(model, g); mx.eval(model.parameters(), opt.state, loss)
    step += 1; seen += B * CTX
    if time.time() - last > 30:
        last = time.time(); print(f"  {last - t0:5.0f}s step {step} seen {seen/1e6:.1f} MB train loss {loss.item()/math.log(2):.3f} bits/byte", flush=True)
ttrain = time.time() - t0
nll = 0.0; cnt = 0; t1 = time.time()
for i in range(0, te.shape[0] - CTX - 1, CTX * 16):
    xs = [te[j:j + CTX + 1] for j in range(i, min(i + CTX * 16, te.shape[0] - CTX - 1), CTX)]
    w = mx.stack(xs); l = nn.losses.cross_entropy(model(w[:, :-1]), w[:, 1:]); nll += l.sum().item(); cnt += l.size
print(f"transformer on CPU: {nparam/1e6:.2f}M params, {L} layers d={D} ctx={CTX}; trained {ttrain:.0f}s, {step} steps, saw {seen/1e6:.1f} MB ({seen/1e6/ttrain:.3f} MB/s, all cores)")
print(f"test: {nll/cnt/math.log(2):.3f} bits/byte on {cnt/1e3:.0f} KB; eval {cnt/1e6/(time.time()-t1):.2f} MB/s")
