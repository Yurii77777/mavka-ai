# vec_eval.py - does the search by meaning find what the search by words misses?
# For every question: does ONE of the passages found by words (BM25), by vectors, by both hold the string of the right answer.
# usage: python3 -I kb/vec_eval.py data/kb data/tok.json NOTEBOOK ...      EXACT=1: also the search over all vectors (needs pv.i8)
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mark
if len(sys.argv) < 4 or not all(os.path.isfile(f) for f in sys.argv[2:]) or not os.path.isfile(sys.argv[1] + "/kb.sqlite"): sys.exit("usage: vec_eval.py data/kb data/tok.json NOTEBOOK ...      every name must be there")
QS = [(f, mark.read(f)) for f in sys.argv[3:]]; EXACT = bool(os.environ.get("EXACT"))      # a notebook is read before the model is opened: a line that breaks the template stops here
if not all(qs for _, qs in QS): sys.exit("vec_eval: no question in " + ", ".join(f for f, qs in QS if not qs))
from kb import KB
kb = KB(sys.argv[1], sys.argv[2]); V = kb.vec(); N = 40
if V is None: sys.exit("vec_eval: the store has no vectors (pvc.i8), or NOVEC is set")
if EXACT and V.pv is None: sys.exit("vec_eval: EXACT=1 reads pv.i8 and the store has none (kb/vec.py build)")
has = lambda ps, g: any(mark.within(" ".join(kb.sents(p)), g) for p in ps)      # a passage alone: an answer cut between two passages is in neither
for f, qs in QS:
    r = {k: 0 for k in ("words", "vec") + ("vec exact",) * EXACT + ("both", "only vec", "only words")}; tv = tw = 0.0      # the search over all vectors has a column only when it was made
    for q, g in qs:
        t = time.time(); pw = [p for p, _ in kb.search(kb.qterms(q), N)]; tw += time.time() - t      # both times run from the question to its passages: the terms, and the vector, of the question are made inside
        t = time.time(); qv = kb.qvec(q); pv = [p for p, _ in V.near(qv, N)] if qv is not None else []; tv += time.time() - t      # a question of question words alone has no place among the vectors: they find nothing
        a, b = has(pw, g), has(pv, g); r["words"] += a; r["vec"] += b; r["both"] += a or b; r["only vec"] += b and not a; r["only words"] += a and not b
        if EXACT and qv is not None: r["vec exact"] += has([p for p, _ in V.near(qv, N, probe=0)], g)
    print(f"{f}: {len(qs)} questions, the right fact in {N} passages: " + ", ".join(f"{k} {v}" for k, v in r.items()) + f"; from a question to its passages {tw/len(qs)*1000:.0f} ms by words, {tv/len(qs)*1000:.1f} ms by vectors")
