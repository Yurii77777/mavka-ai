# vec_eval.py - does the search by meaning find what the search by words misses?
# For every question: is the string of the right answer in the passages found by words (BM25), by vectors, by both.
# usage: python3 -I kb/vec_eval.py data/kb data/tok.json kb/questions.tsv ...
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kb import KB
kb = KB(sys.argv[1], sys.argv[2]); V = kb.vec(); N = 40
has = lambda ps, g: any(x.strip().lower() in " ".join(" ".join(kb.sents(p)) for p in ps).lower() for x in g.split("|"))
for f in sys.argv[3:]:
    qs = [l.rstrip("\n").split("\t") for l in open(f, encoding="utf-8") if l.strip()]; r = {k: 0 for k in ("words", "vec", "vec exact", "both", "only vec", "only words")}; tv = tw = 0.0
    for q, g in qs:
        t = time.time(); pw = [p for p, _ in kb.search(kb.qterms(q), N)]; tw += time.time() - t
        qv = kb.qvec(q); t = time.time(); pv = [p for p, _ in V.near(qv, N)]; tv += time.time() - t; px = [p for p, _ in V.near(qv, N, probe=0)] if os.environ.get("EXACT") else pv
        a, b, c = has(pw, g), has(pv, g), has(px, g); r["words"] += a; r["vec"] += b; r["vec exact"] += c; r["both"] += a or b; r["only vec"] += b and not a; r["only words"] += a and not b
    print(f"{f}: {len(qs)} questions, the right fact in {N} passages: " + ", ".join(f"{k} {v}" for k, v in r.items()) + f"; a question takes {tw/len(qs)*1000:.0f} ms by words, {tv/len(qs)*1000:.1f} ms by vectors")
