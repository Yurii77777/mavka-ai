# names_shadow.py - step 2 of the order of the work (docs/lang.md): does a dictionary find the thing a question names
# more often than the keys the store has now? In shadow: nothing of the store is written, no answer of the model changes.
#
# The question: a name stands in a question in any case ("автора «Божественної комедії»", "батько Тараса Шевченка").
# The book of names (in the store of the world, kb/world.py) holds every name as it is written in the nominative, and the same names by
# the crude keys of today (lang/uk: six letters). Three ways to look a span of words up, on the same spans, the same
# rule of choosing (the longest span that names something; of its things, the ones meant most often):
#   exact          the span as it stands
#   exact + keys   and, when that finds nothing, the span by the crude keys            (what the store can do now)
#   exact + dict   and, when that finds nothing, the span put into the nominative by the dictionary: every word in
#                  the case they share is turned to the nominative of its own number and gender; a word the
#                  dictionary does not know stays as it stands
#   exact + both   the dictionary, and the crude keys when it finds nothing either
# The gold: questions of the teacher that say which thing they name (traced question files; the anchor of a nested
# question). They were written before this measure and none was looked at to shape it.
#
# usage: python3 -I teacher/names_shadow.py data/kb NOTEBOOKS [show]      NOTEBOOKS: the folder of the notebooks of questions, kept outside the project
import sys, os, re, time, sqlite3, itertools, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "kb")); sys.path.insert(0, HERE)
import mark, disk, read_shadow
from common import stems
import pymorphy3
CASES = ("nomn", "gent", "datv", "accs", "ablt", "loct"); W = re.compile(r"[\w'’ʼ-]+"); MOST = 4; TOP = 8; COMBOS = 24
class Dict:
    def __init__(s): s.m = pymorphy3.MorphAnalyzer(lang="uk"); s.c = {}; s.unknown = 0; s.asked = 0
    def word(s, w):                                  # a word -> {case: the nominatives it may come from}, and is it in the dictionary
        if w in s.c: return s.c[w]
        out = collections.defaultdict(set); known = False
        for p in s.m.parse(w):
            if not p.is_known: continue
            known = True; g = set(p.tag.grammemes); case = next((c for c in CASES if c in g), None)
            if case is None: continue
            f = p.inflect({"nomn"})
            if f: out[case].add(f.word.replace("ʼ", "'"))
        s.c[w] = (dict(out), known); return s.c[w]
    def nominatives(s, words):                       # a span -> the spans it may be in the nominative (itself left out)
        R = [s.word(w.lower()) for w in words]; s.asked += len(words); s.unknown += sum(not k for _, k in R); out = []
        for case in CASES[1:]:                       # the words that decline stand in one case; a word that does not, or is not known, stays
            if not any(case in r for r, _ in R): continue
            opts = [sorted(r[case]) if case in r else [w.lower()] for (r, _), w in zip(R, words)]; n = 1
            for o in opts: n *= len(o)
            if n > COMBOS: continue                  # too many ways: not looked up, said in the count
            out += [" ".join(x) for x in itertools.product(*opts)]
        me = " ".join(w.lower() for w in words); return [x for x in dict.fromkeys(out) if x != me]
def spans(q):                                        # the spans of a question that may be a name: up to MOST words, with a capital past the first word or inside quotes
    ws = W.findall(q); quoted = {w for m in re.findall(r"«([^»]+)»", q) for w in W.findall(m)}
    for n in range(min(MOST, len(ws)), 0, -1):
        for i in range(len(ws) - n + 1):
            if any((w[:1].isupper() and i + j > 0) or w in quoted for j, w in enumerate(ws[i:i + n])): yield n, ws[i:i + n]
def find(N, D, q, arm, cost):                        # the things the question names, by one way of looking up -> [thing], the best first
    for n, group in itertools.groupby(spans(q), key=lambda x: x[0]):
        best = None
        for _, ws in group:
            span = " ".join(ws).lower(); rows = N.execute("select art, n from name where name = ?", (span,)).fetchall(); cost[0] += 1
            if not rows and arm == "keys": rows = N.execute("select art, n from sname where key = ?", (" ".join(stems(span)),)).fetchall(); cost[0] += 1
            if not rows and arm in ("dict", "both"):
                tot = collections.Counter()
                for x in D.nominatives(ws):
                    cost[0] += 1
                    for a, k in N.execute("select art, n from name where name = ?", (x,)): tot[a] += k
                rows = list(tot.items())
            if not rows and arm == "both": rows = N.execute("select art, n from sname where key = ?", (" ".join(stems(span)),)).fetchall(); cost[0] += 1
            tot = sum(k for _, k in rows)
            if tot >= 5 and (best is None or tot > best[0]): best = (tot, rows)
        if best: return [a for a, _ in sorted(best[1], key=lambda r: -r[1])]
    return []
def gold(d, nb):                                         # the questions that say which thing they name -> [(question, thing, where it is from)]
    if not os.path.isfile(f"{d}/kb.sqlite"): sys.exit(f"no store {d}")
    c = sqlite3.connect(f"file:{d}/kb.sqlite?mode=ro", uri=True); out = []; art = lambda t: (c.execute("select id from art where title = ?", (t,)).fetchone() or [None])[0]
    for f in read_shadow.notebooks(nb, "kb", "*.tsv"):
        out += [(q, art(th), "one bond") for q, _, th, _ in read_shadow.traced(f) if th]      # a file that is no notebook of questions is left out and named; a broken line stops the measure
    for f in read_shadow.notebooks(nb, "teacher", "compose-*.tsv"):      # no notebook of nested questions stops the measure too: the nested part is not left out in silence
        out += [(t["q"], art(t["anchor"]), "nested") for t in mark.nested(f) if t.get("anchor")]
    seen = set(); return [x for x in out if x[1] is not None and not (x[0] in seen or seen.add(x[0]))] or sys.exit(f"no question of the notebooks in {nb} names a thing of the store")
if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[3:] not in ([], ["show"]): sys.exit("usage: names_shadow.py data/kb NOTEBOOKS [show]")
    d = sys.argv[1]; G = gold(d, sys.argv[2]); N = sqlite3.connect("file:" + disk.world(d) + "?mode=ro", uri=True); D = Dict(); show = "show" in sys.argv      # the questions are read first; the book of names: in the store of the world
    print(f"{len(G)} questions that say which thing they name: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(x[2] for x in G).items()))
    R = {}
    for arm in ("exact", "keys", "dict", "both"):
        cost = [0]; t0 = time.time(); R[arm] = [find(N, D, q, arm, cost) for q, _, _ in G]; dt = time.time() - t0
        for part in ("all", "one bond", "nested"):
            S = [(r, a) for r, (q, a, w) in zip(R[arm], G) if part in ("all", w)]; n = len(S)
            if not n: continue                       # no question of this kind in the notebooks: no line
            top = sum(r[:1] == [a] for r, a in S); in8 = sum(a in r[:TOP] for r, a in S); none = sum(not r for r, a in S); wrong = sum(bool(r) and r[0] != a for r, a in S)
            print(f"  {'exact' if arm == 'exact' else 'exact + ' + arm:13s} {part:9s} the thing first {top:4d} ({top / n:.3f})   among {TOP} {in8:4d} ({in8 / n:.3f})   another thing first {wrong:4d}   nothing found {none:4d}   of {n}" + (f"   lookups a question {cost[0] / len(G):.1f}, {1000 * dt / len(G):.2f} ms" if part == "all" else ""))
    print(f"  the dictionary: of {D.asked} words asked, {D.unknown} are not in it")
    k2d = sum(a in k[:TOP] and a not in x[:TOP] for k, x, (_, a, _) in zip(R["keys"], R["dict"], G)); d2k = sum(a not in k[:TOP] and a in x[:TOP] for k, x, (_, a, _) in zip(R["keys"], R["dict"], G))
    print(f"  among {TOP}: found by the keys and not by the dictionary {k2d}; by the dictionary and not by the keys {d2k}")
    if show:
        for k, x, (q, a, _) in zip(R["keys"], R["dict"], G):
            if (a in k[:TOP]) != (a in x[:TOP]): print(f"    {'keys' if a in k[:TOP] else 'dict'} only: {q}")
