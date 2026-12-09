# senses.py - the check of the layer of context, by a notebook of phrases: does the association choose the thing that is meant?
# For every phrase: what people mean by the word most often (the book of names alone), and what the association chooses in the context.
# usage: python3 -I kb/senses.py data/kb data/tok.json NOTEBOOK
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if len(sys.argv) != 4 or not all(os.path.isfile(f) for f in (sys.argv[1] + "/kb.sqlite", sys.argv[2], sys.argv[3])): sys.exit("usage: senses.py data/kb data/tok.json NOTEBOOK      the three must be there; a line of the notebook: phrase <tab> word <tab> a part of the title that is meant")
Q = [(i, [x.strip() for x in l.rstrip("\n").split("\t")]) for i, l in enumerate(open(sys.argv[3], encoding="utf-8"), 1) if l.strip() and not l.startswith("#")]
bad = [i for i, p in Q if len(p) != 3 or not all(p)]      # the store and the tokenizer are looked for, the notebook is read, before the model is opened
if bad or not Q: sys.exit(f"{sys.argv[3]}: " + (f"line {bad[0]}: three columns are needed (phrase, word, a part of the title)" if bad else "no phrase"))
from kb import KB
from spread import Spread
kb = KB(sys.argv[1], sys.argv[2]); sp = Spread(kb); T = lambda a: kb.c.execute("select title from art where id = ?", (a,)).fetchone()[0]
n = byfreq = byctx = 0; out = []; none = []
for _, (phrase, word, want) in Q:
    r = sp.think(phrase); low = want.lower()      # the part and the title are compared in small letters, both
    ss = next((s for span, k, s in r["senses"] if span == word.lower()), None)
    if not ss or not any(low in T(a).lower() for _, a, _ in ss): none.append((phrase, word, want, [T(a) for _, a, _ in (ss or [])][:4])); continue
    f = max(ss, key=lambda x: x[2]); c = ss[0]; n += 1; fo = low in T(f[1]).lower(); co = low in T(c[1]).lower(); byfreq += fo; byctx += co
    out.append((("+" if co else "-") + ("+" if fo else "-"), phrase, T(f[1]), f[2], T(c[1]), c[0]))
print(f"phrases where the book of names has the thing that is meant: {n} (not there: {len(none)})")
print(f"  by what people mean most often: {byfreq}/{n}")
print(f"  by the association in context:  {byctx}/{n}")
for m, phrase, ft, fp, ct, cv in out: print(f"  {m}  {phrase[:52]:52}  often: {ft[:26]:26} {fp:.2f}  in context: {ct[:26]:26} {cv:.2f}")
for phrase, word, want, got in none: print(f"  ??  {phrase[:52]:52}  «{word}» has no thing with «{want}»: {got}")
