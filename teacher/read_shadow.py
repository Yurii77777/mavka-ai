# read_shadow.py - step 4 of the order of the work (docs/lang.md): how much must be read to reach the passage that
# holds the answer? In shadow, on a closed subset in the store of kb/world.py: the model and its store are not touched.
#
# The reader of today takes the best passages of the whole store, flat, and reads them. The question here: when the
# thing a question names is found FIRST (the exact key), and the content (words, vectors) only ranks the passages of
# that thing, and its lead is read before the rest - is the answer reached with fewer bytes read, and no less often?
# The ways (each gives an order of passages; they are read in that order, 8 at most, until one holds the answer):
#   words          the search of words over all passages (BM25)
#   vectors        the nearest passages by the vector of the question
#   words+vectors  the two orders joined (reciprocal ranks): the flat way of today, as near as the subset allows
#   key, then ...  the things named in the question by the book of names; their passages first, in the joined order
#   key, lead ...  the same, and the lead of the thing named most before all
# And apart: how many questions need no passage at all, for a claim of the thing and the concept holds the answer.
#
# usage: python3 -I teacher/read_shadow.py sids data/kb OUT             the things the questions of the teacher name
#        python3 -I teacher/read_shadow.py STORE.sqlite data/kb         the measure
# NOTEBOOKS=the folder of the notebooks, kept outside the project; its file shadow.txt names the ones read.
import sys, os, re, json, sqlite3, time, collections, zlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "kb")); sys.path.insert(0, HERE)
import mark
from common import stems, L
from world import World
MOST = 8; W = re.compile(r"[\w'’ʼ-]+"); STOP = set(stems(L.STOP))
KINDS = {"single": mark.traced, "nested": mark.nested}
def notebooks(nb):                                   # the notebooks of the shadow measures: the file shadow.txt of the folder names them (kb/mark.py, manifest) -> {"single": [(name, [(question, key, thing, concept)])], "nested": [(name, its questions)]}
    return mark.manifest(nb, "shadow.txt", KINDS)      # a broken line of a notebook, the first one too, stops the measure
def gold(d):                                         # the questions of the teacher that say their thing and their concept -> [(question, key, thing, concept)]
    if not os.path.isfile(f"{d}/kb.sqlite"): sys.exit(f"no store {d}")
    c = sqlite3.connect(f"file:{d}/kb.sqlite?mode=ro", uri=True); out = []
    for _, rows in notebooks(os.environ.get("NOTEBOOKS") or sys.exit("NOTEBOOKS=the folder of the notebooks of questions: they are kept outside the project"))["single"]:
        for q, key, th, co in rows:
            r = c.execute("select sid from art where title = ?", (th,)).fetchone() if th else None
            if r: out.append((q, key, r[0], co))
    return out or sys.exit("no question of the notebooks names a thing of the store")
def named(Wd, q):                                    # the things a question names, by the exact name: the longest span that names something
    ws = W.findall(q); quoted = {w for m in re.findall(r"«([^»]+)»", q) for w in W.findall(m)}
    for n in range(min(4, len(ws)), 0, -1):
        best = None
        for i in range(len(ws) - n + 1):
            if not any((w[:1].isupper() and i + j > 0) or w in quoted for j, w in enumerate(ws[i:i + n])): continue
            rows = Wd.by_name(" ".join(ws[i:i + n]).lower()); tot = sum(k for _, k in rows)
            if tot >= 5 and (best is None or tot > best[0]): best = (tot, rows)
        if best: return [a for a, _ in best[1][:3]]
    return []
if __name__ == "__main__":
    sids = sys.argv[1:2] == ["sids"]
    if len(sys.argv) != 3 + sids or not sids and not os.path.isfile(sys.argv[1]) or sids and (os.path.isdir(sys.argv[3]) or not os.access(os.path.dirname(os.path.abspath(sys.argv[3])), os.W_OK)): sys.exit("usage: read_shadow.py sids data/kb OUT | STORE.sqlite data/kb      the store, or the folder of OUT, must be there")
    if sids:
        nb = os.environ.get("NOTEBOOKS") or sys.exit("NOTEBOOKS=the folder of the notebooks of questions: they are kept outside the project")
        why = mark.apart(sys.argv[3], [f for _, _, f in mark.listed(nb, "shadow.txt", KINDS)], [sys.argv[2]])      # the list is not written over the manifest, a notebook it names wherever that lies, or a file of the store
        if why: sys.exit(f"read_shadow: {why}: nothing is written")
        S = sorted({g[2] for g in gold(sys.argv[2])}); out = sys.argv[3]      # the questions are read first: no empty file is written
        with open(out + ".part", "w", encoding="utf-8") as o: o.write("".join(x + "\n" for x in S))
        os.replace(out + ".part", out); sys.exit()   # the list gets its name when it is whole
    from vec import Vec
    G = gold(sys.argv[2]); Wd = World(sys.argv[1]); c = Wd.c; P = c.execute("select id, thing, ord, body from passage order by id").fetchall()      # the questions are read before anything is opened
    if not P: sys.exit(f"{sys.argv[1]}: no passage: nothing is measured")
    V = Vec(sys.argv[2]); t0 = time.time(); text = {p[0]: " ".join(json.loads(zlib.decompress(p[3]))) for p in P}; ids = np.array([p[0] for p in P]); of = collections.defaultdict(list)
    for p in P: of[p[1]].append(p[0])
    M = np.stack([V.place(V.text(text[i])) for i in ids]).astype(np.float32); size = {i: len(text[i].encode("utf-8")) for i in text}
    print(f"{len(P)} passages of {len(of)} things, {sum(size.values()) / 1e6:.1f} MB of text; their vectors made in {time.time() - t0:.0f} s (the plain way: the weighted words of the passage)")
    G = [g for g in G if g[2] in of]; R = collections.defaultdict(list); claims = 0; reach = 0
    if not G: sys.exit("no question names a thing of the subset: nothing is measured")
    for q, key, thing, concept in G:
        terms = [t for t in dict.fromkeys(stems(q)) if t not in STOP]
        lex = [r[0] for r in c.execute("select rowid from f where f match ? order by rank limit 200", (" OR ".join(terms),))] if terms else []
        ws = [w for w in W.findall(q) if not set(stems(w)) & STOP]; v = V.place(V.text(ws)) if ws else None; den = [int(i) for i in ids[np.argsort(-(M @ v))[:200]]] if v is not None else []
        score = collections.Counter()
        for order in (lex, den):
            for k, i in enumerate(order): score[i] += 1.0 / (60 + k)
        both = [i for i, _ in score.most_common()]; T = named(Wd, q); mine = [i for t in T for i in of.get(t, ())]; inside = sorted(mine, key=lambda i: -score.get(i, 0.0)); rest = [i for i in both if i not in set(mine)]
        lead = of.get(T[0], [])[:1] if T else []     # a thing named that has no passage in the subset has no lead: the way goes on without it
        ways = {"words": lex, "vectors": den, "words+vectors": both, "key, then words+vectors": inside + rest, "key, lead, then words+vectors": lead + [i for i in inside if i not in lead] + rest}
        reach += any(mark.within(text[i], key) for i in of[thing])
        claims += any(mark.right(str(k), key) for k, in c.execute("select key from claim where thing = ? and concept = ? and sign = 1", (thing, concept))) if concept else 0
        for name, order in ways.items():
            read = 0; got = None; k = 0
            for k, i in enumerate(order[:MOST], 1):
                read += size[i]
                if mark.within(text[i], key): got = k; break
            R[name].append((got, read, k))            # k: the passages really read, the answer found or not
    n = len(G); print(f"{n} questions whose thing is in the subset; a passage of that thing holds the answer for {reach}; a claim of the thing and the concept holds it for {claims} ({claims / n:.2f}): no passage is read for those")
    for name, r in R.items():
        hit = [x for x in r if x[0]]; print(f"  {name:30s} the answer within {MOST} passages {len(hit):4d} ({len(hit) / n:.3f}); in the first {sum(x[0] == 1 for x in r):4d}; bytes of text read a question {sum(x[1] for x in r) / n:7.0f}; passages read a question {sum(x[2] for x in r) / n:.2f}")
