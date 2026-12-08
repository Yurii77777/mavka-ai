# write.py - the whole chain: the index finds, the reader votes for the fact, the answer is said in a sentence.
# First choice: the question itself turned into a statement with the fact put in (kb.py say) - no generation at all.
# Second choice, for questions of an unknown shape: the writer below. Last: a quote from the encyclopedia.
# The writer is the small network (6.3M parameters) taught on the lessons of teacher/writer_lessons.py: "words of the subject : the fact > sentence".
# It writes 24 drafts. A draft is thrown away when it does not say the fact, when it brings a name, a number or a
# word of its own that the question did not have, when it repeats itself, or when it loses the subject of the question.
# The smoothest of the rest is the answer. No draft is left -> the answer is the short quote from the encyclopedia.
# usage: python3 -I kb/write.py data/kb data/tok.json data/w/writer.safetensors [--eval questions.tsv data/nn-6m.safetensors] ["question" ...]
import sys, os, re, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mlx.core as mx, mlx.nn as nn
from common import stems, stem, WORD, L
import mark
from net import load_net, CTX
from kb import KB, QSTOP
from write_form import lesson
d, tokp, wpath = sys.argv[1:4]; rest = sys.argv[4:]
kb = KB(d, tokp); tk = kb.tk; V = len(tk.vocab); writer = load_net(V, wpath)
def draft(head, rng, temp=0.7, topk=20, maxlen=45):
    seq = [1] + tk.encode(head); n0 = len(seq); lp = 0.0
    while len(seq) - n0 < maxlen and len(seq) < CTX:
        p = np.array(mx.softmax(writer(mx.array([seq]))[0, -1])).astype(np.float64); q = p ** (1 / temp); idx = np.argsort(q)[-topk:]; q = q[idx] / q[idx].sum()
        t = int(rng.choice(idx, p=q)); lp -= math.log(p[t] + 1e-12)
        if t == 1: return tk.decode(seq[n0:]).strip(), lp / max(1, len(seq) - n0 + 1), True
        seq.append(t)
    return tk.decode(seq[n0:]).strip(), lp / max(1, len(seq) - n0), False
def quote(snt, key, terms):                         # the shortest run of clauses of the source that holds the fact
    if len(snt) <= 140: return snt
    parts = re.split(r"(?<=[,;:])\s+|\s+—\s+", snt); k = stem(key)
    i = next((j for j, p in enumerate(parts) if k in stems(p)), 0); a = b = i
    while len(" ".join(parts[a:b + 1])) < 60 and (a > 0 or b < len(parts) - 1):
        if a > 0: a -= 1
        elif b < len(parts) - 1: b += 1
    return " ".join(parts[a:b + 1]).rstrip(",;:") + ("" if b == len(parts) - 1 else " …")
def write(q, seed=7, n=24):
    r = kb.answer(q)
    if not r: return None
    rng = np.random.default_rng(seed); k = stem(r["key"]); terms = set(kb.qterms(q)); st = kb.say(q, r)
    if st: n = 0                                    # the statement is ready: the network is not asked to write
    subj = [w for w in WORD.findall(q) if len(w) > 3 and stem(w) not in QSTOP][:4]
    head = lesson(subj, r["key"]).rstrip(); good = []; said = 0
    allowed = set(stems(q)) | {k}
    for _ in range(n):
        c, nats, done = draft(head, rng, 0.6); ws = WORD.findall(c); cs = set(stems(c))
        if not (done and k in cs and len(c) > 15): continue
        said += 1
        new_names = [w for i, w in enumerate(ws) if (w[0].isdigit() or (w[0].isupper() and i > 0)) and stem(w) not in allowed]     # a name or a number nobody gave it
        extra = [w for w in ws if len(w) > 4 and stem(w) not in allowed and stem(w) not in QSTOP]                                 # its own words
        cover = sum(kb.idf(t) for t in terms if t in cs) / (sum(kb.idf(t) for t in terms) or 1)
        body = [stem(w) for w in ws if len(w) > 3]
        if new_names or extra or cover < 0.8 or len(body) != len(set(body)) or not c[0].isupper() or c[-1] not in ".!": continue
        good.append((nats, c))
    r["written"] = min(good)[1] if good else None; r["drafts"] = len(good)
    r["said"] = said; r["stated"] = st; r["quote"] = quote(r["answer"], r["key"], terms)
    r["text"] = r["stated"] or r["written"] or r["quote"]; r["how"] = "stated" if r["stated"] else "written" if r["written"] else "quote"
    # what the user hears: the fact when sure; the guess, named as a guess, with the other candidates, when in doubt; "I do not know" otherwise
    r["reply"] = r["text"] if r["level"] == "sure" else L.T["unknown"] if r["level"] == "none" else \
        f"{L.T['guess']} {r['text']}" + (f" {L.T['others'].capitalize()}: {', '.join(r['others'][:2])}." if r["others"] else "")
    return r
if rest and rest[0] == "--eval":
    qs = [l.rstrip("\n").split("\t") for l in open(rest[1], encoding="utf-8") if l.strip()]; base = load_net(V, rest[2])
    def smooth(text):                                # how surprised the untouched network is by the sentence, nats per token
        t = ([1] + tk.encode(text) + [1])[:CTX + 1]; lp = nn.log_softmax(base(mx.array([t[:-1]])), axis=-1)
        return float(-mx.take_along_axis(lp, mx.array([t[1:]])[..., None], axis=-1).mean().item())
    t0 = time.time(); res = [(q, g, write(q)) for q, g in qs]; dt = (time.time() - t0) / len(qs)
    strict = lambda r, gold: bool(r) and mark.right(r["key"], gold)
    ok = [strict(r, g) for q, g, r in res]; wr = [bool(r and r["written"]) for q, g, r in res]
    full = [o and bool(r) and len(set(kb.qterms(q)) & set(stems(r["text"]))) >= max(1, len(kb.qterms(q)) // 2) for (q, g, r), o in zip(res, ok)]
    print(f"{rest[1]}: {len(qs)} questions, {dt:.1f} s per question")
    print(f"  the reader names the right fact: {sum(ok)}/{len(qs)}")
    print(f"  drafts that say the fact: {np.mean([r['said'] for q, g, r in res if r]):.1f} of 24; drafts that also pass the check: {np.mean([r['drafts'] for q, g, r in res if r]):.1f} of 24")
    print(f"  answers written by the network: {sum(wr)}/{len(qs)}; answers given as a quote: {len(qs)-sum(wr)}/{len(qs)}")
    print(f"  written answers with the right fact: {sum(o for o, w in zip(ok, wr) if w)}/{sum(wr)}; quotes with the right fact: {sum(o for o, w in zip(ok, wr) if not w)}/{len(qs)-sum(wr)}")
    print(f"  final answer says the right fact and at least half of the words of the question: {sum(full)}/{len(qs)}")
    ws = [smooth(r["written"]) for q, g, r in res if r and r["written"]]; ss = [smooth(r["answer"]) for q, g, r in res if r]
    print(f"  smoothness (surprise of the untouched network, nats/token): written sentences {np.mean(ws):.2f}, sentences of the encyclopedia {np.mean(ss):.2f}")
    for h, name in (("stated", "the question turned into a statement with the fact"), ("written", "written by the network"), ("quote", "quote from the encyclopedia")):
        m = [bool(r) and r["how"] == h for q, g, r in res]; print(f"  answers as {name}: {sum(m)}/{len(qs)}, with the right fact {sum(o for o, x in zip(ok, m) if x)}/{sum(m)}")
    sure = [bool(r and r["confirmed"]) for q, g, r in res]; print(f"  sure answers: {sum(sure)}/{len(qs)}, with the right fact {sum(o for o, x in zip(ok, sure) if x)}/{sum(sure)}")
    lv = [r["level"] if r else "none" for q, g, r in res]; n = {k: lv.count(k) for k in ("sure", "doubt", "none")}; rt = {k: sum(o for o, x in zip(ok, lv) if x == k) for k in n}
    print(f"  three levels: sure {n['sure']} (right {rt['sure']}), in doubt {n['doubt']} (the guess is right in {rt['doubt']}), does not know {n['none']} (the hidden guess was right in {rt['none']})")
    print(f"  said as a fact and wrong: {n['sure'] - rt['sure']}/{len(qs)}")
    for (q, g, r), o in zip(res, ok):
        if r: print(f"  {'+' if o else '-'}{r['how'][0]}{'!' if r['confirmed'] else ' '} {q} -> {r['reply']}")
else:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "old")); from think import Think, show; TH = Think(kb)     # the old cutter of questions (old/think.py): this tool is as old
    for q in rest:
        t0 = time.time(); t = TH.think(q)               # a question that needs several facts goes by steps
        if t: print(f"? {q}\n  {show(t)}\n  [{(time.time()-t0)*1000:.0f} мс]"); continue
        r = write(q)
        if not r: print(f"? {q}\n  Не знаю."); continue
        if r["level"] == "none": print(f"? {q}\n  Не знаю.\n  [{(time.time()-t0)*1000:.0f} мс]"); continue
        print(f"? {q}\n  {r['reply']}\n  джерело, стаття «{r['source']}»: {r['quote']}\n  [{(time.time()-t0)*1000:.0f} мс]")
