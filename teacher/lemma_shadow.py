# lemma_shadow.py - step 7 of the order of the work (docs/lang.md), its trial: are passages found better by the words of
# the dictionary (lemmas) than by the keys of today (lang/: the legacy stems)? In shadow, on the closed subset of
# step 4 (teacher/read_shadow.py): the model and its store are not touched, nothing is fitted.
#
# The same passages are indexed three times, and the same questions of the teacher search each index by words alone:
#   keys of today   every word by its legacy key
#   dictionary      every word by ALL the lemmas the dictionary gives for it (the first alone is a poor key: a form
#                   may come from several words); a word the dictionary does not know stays as it is written
#   both            the two sets of keys together
# The measure is that of step 4: the passages are read in the order of the search (BM25), 8 at most, until one holds
# the answer.
#
# usage: python3 -I teacher/lemma_shadow.py SUBSET_STORE.sqlite data/kb
import sys, os, re, json, sqlite3, time, zlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "kb")); sys.path.insert(0, HERE)
import mark, read_shadow
from common import stems, L
import pymorphy3
MOST = 8; W = re.compile(r"[\w'’ʼ-]+")
class Dict:
    def __init__(s): s.m = pymorphy3.MorphAnalyzer(lang="uk"); s.c = {}; s.asked = s.unknown = 0
    def word(s, w):                                  # a word -> the lemmas it may be a form of (itself when the dictionary does not know it)
        w = w.lower(); s.asked += 1
        if w not in s.c:
            k = sorted({p.normal_form for p in s.m.parse(w) if p.is_known}); s.c[w] = (k or [w], bool(k))
        s.unknown += not s.c[w][1]; return s.c[w][0]
if __name__ == "__main__":
    if len(sys.argv) != 3 or not os.path.isfile(sys.argv[1]): sys.exit("usage: lemma_shadow.py SUBSET_STORE.sqlite data/kb      the store must be there")
    G = read_shadow.gold(sys.argv[2]); c = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)      # the questions are read before anything is opened; the store is read, never written
    P = c.execute("select id, thing, body from passage order by id").fetchall() or sys.exit(f"{sys.argv[1]}: no passage: nothing is measured")
    D = Dict(); t0 = time.time(); key = lambda x: "k" + x.encode("utf-8").hex()      # a key of the index: letters and digits only, whatever the word
    text = {i: " ".join(json.loads(b if isinstance(b, str) else zlib.decompress(b))) for i, _, b in P}; of = {}      # a store built before the texts were packed holds them plain
    for i, th, _ in P: of.setdefault(th, []).append(i)
    m = sqlite3.connect(":memory:"); ways = {"keys of today": lambda t: stems(t), "dictionary": lambda t: [x for w in W.findall(t) for x in D.word(w)]}
    ways["both"] = lambda t: ["s" + x for x in ways["keys of today"](t)] + ["d" + x for x in ways["dictionary"](t)]
    for k, (name, f) in enumerate(ways.items()):
        m.execute(f"create virtual table f{k} using fts5(body, content='')"); m.executemany(f"insert into f{k}(rowid, body) values (?,?)", ((i, " ".join(key(x) for x in f(text[i]))) for i in text))
    print(f"{len(P)} passages of {len(of)} things indexed three ways in {time.time() - t0:.0f} s; of {D.asked} words of the passages the dictionary does not know {D.unknown} ({D.unknown / max(1, D.asked):.3f})", flush=True)
    G = [g for g in G if g[2] in of]; n = len(G) or sys.exit("no question names a thing of the subset: nothing is measured"); R = {name: [] for name in ways}; stop = {name: {key(x) for x in f(" ".join(L.STOP))} for name, f in ways.items()}; D.asked = D.unknown = 0
    for q, k_, thing, concept in G:
        for k, (name, f) in enumerate(ways.items()):
            terms = [t for t in dict.fromkeys(key(x) for x in f(q)) if t not in stop[name]]
            order = [r[0] for r in m.execute(f"select rowid from f{k} where f{k} match ? order by rank limit ?", (" OR ".join(terms), MOST))] if terms else []
            R[name].append(next((j + 1 for j, i in enumerate(order) if mark.within(text[i], k_)), None))
    print(f"{n} questions whose thing is in the subset; of the words of the questions the dictionary does not know {D.unknown / max(1, D.asked):.3f}")
    for name, r in R.items(): print(f"  {name:15s} the answer within {MOST} passages {sum(x is not None for x in r):4d} ({sum(x is not None for x in r) / n:.3f}); in the first {sum(x == 1 for x in r):4d} ({sum(x == 1 for x in r) / n:.3f})")
    a, b = R["keys of today"], R["dictionary"]; print(f"  question by question: the dictionary reaches {sum(1 for x, y in zip(a, b) if y and not x)} that the keys of today do not; the keys of today reach {sum(1 for x, y in zip(a, b) if x and not y)} that the dictionary does not")
