# cover.py - where knowledge is lost: a fact is followed from the article to the answer.
#
# A traced file (kb/mark.py) names, for every question, the thing it is about and the concept that holds the answer.
# With the two labels nothing is guessed: the bond (thing, concept, a value right by the key) is looked for at every
# station of its way, and a question is counted at the first station where the bond is not there.
#
# The way of knowledge (does the graph hold the bond? the question is not looked at):
#   no article        the store has no article of that title
#   not in the source the article does not hold a right value: not in its card, not in its text
#   not read          the article holds a right value, and no witness says it of this concept. The note tells where it
#                     stands: under which field of the card, or only in the text
#   bond weak         a witness says it, and the bond is believed under a half: it is not said
#   other value       the bond is believed, and another value of the same concept is believed more: only that is said
# The way of the question (the graph holds the bond; is it reached?):
#   name not read     the thing is not among those that carry the name read from the question (or no name was read)
#   thing cut         it carries the name in under 5% of the uses: cut before the choice
#   thing not tried   it stayed, and was not among the things whose bonds are tried
#   no word           no word of the question leads to the concept
#   other path        the path was built, and a path to another concept or of another thing scored more
#   under the floor   the path was the best one, under the floor of the graph (0.8): the reader answered
#   said wrong        the graph said this very bond, and the answer is wrong by the key: the key and the bond disagree
#   reached           the graph said this very bond, and the answer is right
# Beside the station, the end is told for every question: is the answer right (the reader, or another bond, may say a
# right word where the bond of the label is lost), and was it said as a fact.
# The triples themselves are judged too, with no question: of the labelled (thing, concept) the graph says a value for
# (the most believed, at a half or more), how many are right by the key - the precision - and of all the labelled
# pairs that have an article, how many the graph says right - the recall.
#
# usage: python3 -I kb/cover.py data/kb data/tok.json FILE [FILE ...] [out=trace.tsv]
#        out= writes a line for every question: file, question, key, thing, concept, station, note, answer, right, level, way
import sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("LIVE", "1")
from exam import Exam
import mark
KNOW = ("no article", "not in the source", "not read", "bond weak", "other value")
ASK = ("name not read", "thing cut", "thing not tried", "no word", "other path", "under the floor", "said wrong", "reached")
class Cover(Exam):
    def art(s, thing): r = s.kb.c.execute("select id, p0, np from art where title = ?", (thing,)).fetchone(); return r
    def text(s, p0, n): return " ".join(x for p in range(p0, p0 + n) for x in s.kb.sents(p))
    def value(s, obj, val):                           # what a line of the log says as an answer: the thing it points at, or its value
        return s.title(int(obj[1:])) if obj and obj.startswith("#") else val
    def known(s, a, p0, n, f, key):                   # the way of knowledge -> (station or None, note, what the graph says of the concept, is that right)
        E = s.g.execute("select dst, key, p from edge where src = ? and concept = ? order by p desc", (a, f)).fetchall()
        top = E[0] if E and E[0][2] >= 0.5 else None; says = s.said(top[0], top[1]) if top else ""; ok = bool(top) and mark.right(says, key)
        good = [e for e in E if mark.right(s.said(e[0], e[1]), key)]
        if ok: return None, "", says, True
        if good: g = good[0]; return ("bond weak", f"{s.said(g[0], g[1])}: believed at {g[2]:.3f}", says, False) if g[2] < 0.5 else ("other value", f"{says} ({top[2]:.3f}) over {s.said(g[0], g[1])} ({g[2]:.3f})", says, False)
        if any(mark.right(s.value(o, v), key) for o, v in s.g.execute("select obj, val from say where src = ? and concept = ? and sign > 0", (a, f))): return "bond weak", "said, and no bond was made of it", says, False
        fields = [fl for fl, v in s.kb.c.execute("select field, val from box where art = ?", (a,)) if mark.within(v, key)]
        other = sorted({c for c, o, v in s.g.execute("select concept, obj, val from say where src = ? and concept != ? and sign > 0", (a, f)) if mark.right(s.value(o, v), key)})
        tail = f"; said of another concept: {', '.join(other)}" if other else ""
        if fields: return "not read", "card: " + ", ".join(sorted(set(fields))) + tail, says, False
        if mark.within(s.text(p0, n), key): return "not read", "text" + tail, says, False
        return "not in the source", tail[2:], says, False
    def asked(s, a, f, key, ans, way, name, paths, tried):   # the way of the question -> (station, note)
        if a not in tried:
            if not name or a not in {x for x, _ in name[1]}: return "name not read", f"read «{name[0]}»" if name else "no name was read"
            tot = sum(k for _, k in name[1]) or 1; share = dict(name[1])[a] / tot
            return ("thing not tried" if a in {x for x, _ in name[2]} else "thing cut"), f"{share:.3f} of the uses of «{name[0]}»"
        mine = [p for p in paths if p["thing"] == a and p["concept"] == f]
        if not mine: return "no word", ""
        w = max(mine, key=lambda p: p["v"]); top = max(paths, key=lambda p: p["v"])
        if top is not w: return "other path", f"{s.title(top['thing'])} --{top['concept']}--> ({top['v']:.2f}) over ({w['v']:.2f})"
        if way != "graph": return "under the floor", f"the path scored {w['v']:.2f}"
        return ("reached" if mark.right(ans, key) else "said wrong"), ""
    def one(s, q, key, thing, f):                     # -> (station, note, the answer, right, level, way, what the graph says of the pair, is that right)
        ans, level, way, name, paths, tried = s.ask(q); ok = mark.right(ans, key); r = s.art(thing)
        if not r: return "no article", "", ans, ok, level, way, "", None
        st, note, says, good = s.known(r[0], r[1], r[2], f, key)
        if st is None: st, note = s.asked(r[0], f, key, ans, way, name, paths, tried)
        return st, note, ans, ok, level, way, says, good
def table(rows, name):                               # rows: (file, q, key, thing, concept, station, note, answer, right, level, way, says, good)
    n = len(rows); ok = sum(r[8] for r in rows); fact = [r for r in rows if r[9] == "sure"]; pairs = [r for r in rows if r[5] != "no article"]; said = [r for r in pairs if r[11]]
    print(f"{name}: {n} questions; right {ok}, said as a fact {len(fact)}, wrong of them {sum(not r[8] for r in fact)}")
    if said: print(f"  the triples: of {len(pairs)} labelled pairs with an article the graph says a value for {len(said)}; right {sum(r[12] for r in said)} of them (precision {sum(r[12] for r in said)/len(said):.3f}); recall {sum(r[12] for r in said)/len(pairs):.3f}")
    by = collections.Counter(r[5] for r in rows); good = collections.Counter(r[5] for r in rows if r[8]); sure = collections.Counter(r[5] for r in rows if r[9] == "sure" and not r[8])
    for head, stages in (("the way of knowledge: the graph does not hold the bond", KNOW), ("the way of the question: the graph holds the bond", ASK)):
        print(f"  {head}: {sum(by[st] for st in stages)}    (the station: questions; answered right all the same; wrong as a fact)")
        for st in stages:
            if by[st]: print(f"    {st:18s} {by[st]:4d}   {good[st]:4d}   {sure[st]:4d}")
    lost = collections.Counter((r[5], r[4]) for r in rows if r[5] != "reached")
    print("  the largest losses by concept: " + "; ".join(f"{st} / {f}: {k}" for (st, f), k in lost.most_common(12)))
    where = collections.Counter(x.split("; said of")[0] for r in rows if r[5] == "not read" for x in ([r[6]] if r[6].startswith("text") else r[6].split("; said of")[0][6:].split(", ")))
    if where: print("  not read, where the value stands (a card field, or the text): " + "; ".join(f"{w}: {k}" for w, k in where.most_common(15)))
if __name__ == "__main__":
    d, tokp = sys.argv[1:3]; files = [a for a in sys.argv[3:] if not a.startswith("out=")]; out = next((a[4:] for a in sys.argv[3:] if a.startswith("out=")), None)
    if not files: sys.exit("usage: cover.py data/kb data/tok.json FILE [FILE ...] [out=trace.tsv]")
    qs = [(f,) + r for f in files for r in mark.traced(f, must=True)]; e = Cover(d, tokp); rows = [r + e.one(*r[1:]) for r in qs]
    for f in files: table([r for r in rows if r[0] == f], f)
    if len(files) > 1: table(rows, "all")
    if out:
        with open(out, "w", encoding="utf-8") as o:
            for r in rows: o.write("\t".join(str(x) for x in r[:11]) + "\n")
