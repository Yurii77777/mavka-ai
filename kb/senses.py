# senses.py - the check of the layer of context, by a notebook of phrases: does the association choose the thing that is meant?
# For every phrase: what people mean by the word most often (the book of names alone), and what the association chooses in the context.
# A phrase is judged only when the thing that is meant is among the candidates of the word (kb/spread.py keeps the eight
# things people mean most often). One that is not is counted by why: the book of names has no such thing for the word;
# it has one, below the cut of eight; the word was not read as a name at all.
# Of things meant equally often, "most often" is the one of the smaller number in the store: the context has no say in it.
# usage: python3 -I kb/senses.py data/kb data/tok.json NOTEBOOK
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if len(sys.argv) != 4 or not all(os.path.isfile(f) for f in (sys.argv[1] + "/kb.sqlite", sys.argv[2], sys.argv[3])): sys.exit("usage: senses.py data/kb data/tok.json NOTEBOOK      the three must be there; a line of the notebook: phrase <tab> word <tab> a part of the title that is meant")
Q = [(i, [x.strip() for x in l.rstrip("\n").split("\t")]) for i, l in enumerate(open(sys.argv[3], encoding="utf-8"), 1) if l.strip() and not l.startswith("#")]
bad = [i for i, p in Q if len(p) != 3 or not all(p)]      # the store and the tokenizer are looked for, the notebook is read, before the model is opened
if bad or not Q: sys.exit(f"{sys.argv[3]}: " + (f"line {bad[0]}: three columns are needed (phrase, word, a part of the title)" if bad else "no phrase"))
from kb import KB
from spread import Spread, SEEN
from common import stem
kb = KB(sys.argv[1], sys.argv[2]); sp = Spread(kb); T = lambda a: kb.c.execute("select title from art where id = ?", (a,)).fetchone()[0]
def every(word):                                     # all the things the book of names has for the word, before the cut: read as kb/spread.py sources() reads a stretch
    ws = re.findall(r"[\w'’-]+", word); rows = sp.names.execute("select art, n from name where name = ? order by art", (" ".join(ws).lower(),)).fetchall()
    return [a for a, _ in (rows if sum(r[1] for r in rows) >= SEEN else sp.meant(" ".join(stem(w) for w in ws)))]
n = byfreq = byctx = 0; out = []; none = []; why = {"absent from the book of names": 0, "below the cut of eight": 0, "the word is not read as a name": 0}
for _, (phrase, word, want) in Q:
    r = sp.think(phrase); low = want.lower()      # the part and the title are compared in small letters, both
    ss = next((s for span, k, s in r["senses"] if span == word.lower()), None)
    if not ss or not any(low in T(a).lower() for _, a, _ in ss):
        w = "absent from the book of names" if not any(low in T(a).lower() for a in every(word)) else "below the cut of eight" if ss else "the word is not read as a name"
        why[w] += 1; none.append((phrase, word, want, [T(a) for _, a, _ in (ss or [])][:4], w)); continue
    f = max(ss, key=lambda x: (x[2], -x[1])); c = ss[0]; n += 1; fo = low in T(f[1]).lower(); co = low in T(c[1]).lower(); byfreq += fo; byctx += co
    out.append((("+" if co else "-") + ("+" if fo else "-"), phrase, T(f[1]), f[2], T(c[1]), c[0]))
print(f"phrases where the thing that is meant is a candidate of the word: {n}; not judged {len(none)}: " + ", ".join(f"{k} {v}" for k, v in why.items()))
print(f"  by what people mean most often: {byfreq}/{n}")
print(f"  by the association in context:  {byctx}/{n}")
for m, phrase, ft, fp, ct, cv in out: print(f"  {m}  {phrase[:52]:52}  often: {ft[:26]:26} {fp:.2f}  in context: {ct[:26]:26} {cv:.2f}")
for phrase, word, want, got, w in none: print(f"  ??  {phrase[:52]:52}  «{word}», «{want}»: {w}; the first candidates: {got}")
