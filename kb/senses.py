# senses.py - the check of the layer of context, by a notebook of phrases: does the association choose the thing that is meant?
# For every phrase: what people mean by the word most often (the book of names alone), and what the association chooses in the context.
# usage: python3 -I kb/senses.py data/kb data/tok.json NOTEBOOK
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kb import KB
from spread import Spread
kb = KB(sys.argv[1], sys.argv[2]); sp = Spread(kb); T = lambda a: kb.c.execute("select title from art where id = ?", (a,)).fetchone()[0]
n = byfreq = byctx = 0; out = []; none = []
for l in open(sys.argv[3], encoding="utf-8"):
    if not l.strip() or l.startswith("#"): continue
    phrase, word, want = [x.strip() for x in l.rstrip("\n").split("\t")]; r = sp.think(phrase)
    ss = next((s for span, k, s in r["senses"] if span == word.lower()), None)
    if not ss or not any(want in T(a).lower() for _, a, _ in ss): none.append((phrase, word, want, [T(a) for _, a, _ in (ss or [])][:4])); continue
    f = max(ss, key=lambda x: x[2]); c = ss[0]; n += 1; fo = want in T(f[1]).lower(); co = want in T(c[1]).lower(); byfreq += fo; byctx += co
    out.append((("+" if co else "-") + ("+" if fo else "-"), phrase, T(f[1]), f[2], T(c[1]), c[0]))
print(f"phrases where the book of names has the thing that is meant: {n} (not there: {len(none)})")
print(f"  by what people mean most often: {byfreq}/{n}")
print(f"  by the association in context:  {byctx}/{n}")
for m, phrase, ft, fp, ct, cv in out: print(f"  {m}  {phrase[:52]:52}  often: {ft[:26]:26} {fp:.2f}  in context: {ct[:26]:26} {cv:.2f}")
for phrase, word, want, got in none: print(f"  ??  {phrase[:52]:52}  «{word}» has no thing with «{want}»: {got}")
