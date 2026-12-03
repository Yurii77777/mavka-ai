# complete.py - continue a sentence: the small network writes, the store on disk supplies the facts.
#   net     the network alone
#   mem     + the exact memory of the whole store, weighed by the learned gate (kb/eval.py fits and saves it)
#   local   + a memory of the few passages the search finds for the prompt (hand-set weights, not fitted)
#   check   + the reader (kb.py answer) votes for the fact; up to 5 attempts must say it, else the source sentence is quoted
# usage: python3 -I kb/complete.py data/kb data/tok.json data/nn-6m.safetensors [--eval kb/prompts.tsv] ["prompt" ...]
import sys, os, re, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import stems, stem, WORD
from net import load_net, Mem, next_probs
from kb import KB
d, tokp, wpath = sys.argv[1:4]; rest = sys.argv[4:]
kb = KB(d, tokp); tk = kb.tk; V = len(tk.vocab); model = load_net(V, wpath); mem = Mem(d + "/tok.u16", d + "/sa.u32"); W = np.load(d + "/gate.npy")
TEMP, TOPK = 0.4, 10
def oh(x, n): o = np.zeros(n); o[int(min(max(x, 0), n - 1))] = 1; return o
def dist(k, toks, cnts):
    p = np.zeros(V); n = cnts.sum()
    if n: p[toks] = cnts / n
    return p, n
class Local:                                            # the retrieved passages as a tiny memory of their own
    def __init__(s, toks): s.t = list(toks); s.uni = np.bincount(s.t, minlength=V) / max(1, len(s.t))
    def next(s, seq):
        for k in range(min(8, len(seq)), 0, -1):
            pat = seq[-k:]; c = np.zeros(V)
            for i in range(k, len(s.t)):
                if s.t[i - k:i] == pat: c[s.t[i]] += 1
            if c.sum(): return k, 0.85 * c / c.sum() + 0.15 * s.uni
        return 0, s.uni
WL = [0.05, 0.15, 0.35, 0.5, 0.6, 0.7, 0.75, 0.8, 0.8]
def generate(prompt, mode, rng, maxlen=40):
    seq = [1] + tk.encode(prompt); n0 = len(seq); loc = None
    if mode in ("local", "check"):
        found = kb.search(kb.qterms(prompt), 6)
        if found: loc = Local(np.concatenate([kb.toks(p) for p, _ in found]))
    while len(seq) - n0 < maxlen:
        pn = next_probs(model, seq); p = pn
        if mode != "net":
            k1, t1, c1, _ = mem.next(seq, 16, 1, 8192); k2, t2, c2, _ = mem.next(seq, 16, 8, 8192)
            p1, n1 = dist(k1, t1, c1); p2, n2 = dist(k2, t2, c2)
            if k1 == 0: p1[:] = 0
            f = np.concatenate([oh(k1, 17), oh(np.log2(max(n1, 1)), 12), oh(k2, 17), oh(np.log2(max(n2, 1)) / 2, 12), oh(pn.max() * 10, 11), oh(-(pn * np.log(pn + 1e-12)).sum(), 9), [1.0]])
            z = f @ W; g = np.exp(z - z.max()); g /= g.sum(); p = g[0] * pn + g[1] * p1 + g[2] * p2
            if loc: kl, pl = loc.next(seq[1:]); p = (1 - WL[kl]) * p + WL[kl] * pl
        p = p ** (1 / TEMP); idx = np.argsort(p)[-TOPK:]; q = p[idx] / p[idx].sum(); t = int(rng.choice(idx, p=q))
        if t == 1: break
        seq.append(t)
    return tk.decode(seq[n0:])
def run(prompt, mode, seed=7):
    rng = np.random.default_rng(seed)
    if mode != "check": return generate(prompt, mode, rng), None
    r = kb.answer(prompt)                                   # the reader votes for the fact first; the writer must say that fact
    if not r: return generate(prompt, "local", rng), 0
    k = stem(r["key"])
    for a in range(5):
        c = generate(prompt, "check", rng)
        if k in stems(c): return c, a + 1
    return " … " + r["answer"], 9                           # no attempt holds the fact: quote the encyclopedia instead
if rest and rest[0] == "--eval":
    ps = [l.rstrip("\n").split("\t") for l in open(rest[1], encoding="utf-8") if l.strip()]
    for mode in ("net", "mem", "local", "check"):
        t0 = time.time(); ok = 0; okc = nc = 0; lines = []
        for pr, gold in ps:
            c, a = run(pr, mode); r = any(g.lower() in c.lower() for g in gold.split("|")); ok += r
            if a: nc += 1; okc += r
            lines.append(f"    {'+' if r else '-'}{'' if a is None else ('q' if a == 9 else 'c' if a else '?')} {pr}{c}")
        print(f"{mode}: {ok}/{len(ps)} continuations hold the right fact; {(time.time()-t0)/len(ps):.1f} s per prompt" + (f"; passed the check {nc}, right among them {okc}; right among the rest {ok-okc}/{len(ps)-nc}" if mode == "check" else ""))
        print("\n".join(lines), flush=True)
else:
    for pr in rest:
        for mode in ("net", "mem", "local", "check"):
            c, a = run(pr, mode); print(f"[{mode:5}] {pr}{c}" + ("" if a is None else ("   (цитата з енциклопедії)" if a == 9 else "   (факт підтверджено, спроба %d)" % a if a else "   (читач нічого не знайшов)")))
