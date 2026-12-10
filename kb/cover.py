# cover.py - where knowledge is lost: a fact is followed from the article to the answer.
#
# A traced file (kb/mark.py) names, for every question, the thing it is about and the concept that holds the answer.
# With the two labels nothing is guessed: the bond (thing, concept, a value right by the key) is looked for at every
# station of its way, and a question is counted at the first station where the bond is not there.
#
# The way of knowledge (does the graph hold the bond? the question is not looked at):
#   no article        the store has no article of that title
#   not in the source the text of the thing does not hold a right value
#   not read          the text of the thing holds a right value, and no witness says it of this concept (the raw cards
#                     are on the desk of the teacher, not in the store: look there for the field that was not taken)
#   bond weak         a witness says it, and the bond is believed under a half: it is not said
#   other value       the bond is believed, and another value of the same concept is believed more: only that is said
# The way of the question (the graph holds the bond; is it reached?):
#   name not read     the thing is not among those that carry the name read from the question (or no name was read)
#   thing cut         it carries the name in under 5% of the uses: cut before the choice
#   thing not tried   it stayed, and was not among the things whose bonds are tried
#   no word           no word of the question leads to the concept
#   other path        the path was built, and a path to another concept or of another thing scored more
#   under the floor   the path was the best one, under the floor of the graph (0.8): the reader answered
#   reader chosen     the path was the best one, and the choice (kb/choose.py) held the reader likelier right: no floor is asked there
#   said wrong        the graph said this very bond, and the answer is wrong by the key: the key and the bond disagree
#   reached           the graph said this very bond, and the answer is right
# Beside the station, the end is told for every question: is the answer right (the reader, or another bond, may say a
# right word where the bond of the label is lost), and was it said as a fact.
# The triples themselves are judged too, with no question: of the labelled (thing, concept) the graph says a value for
# (the most believed, at a half or more), how many are right by the key - the precision - and of all the labelled
# pairs that have an article, how many the graph says right - the recall. A pair is counted once, however many
# questions ask of it and however their keys are written: the graph says one value of it, and that value is right when
# the key of any of its questions takes it (the pairs whose keys judge it both ways are counted in the line). The
# recall is printed also when the graph says a value for none of the pairs: it is 0 then, and there is no precision.
#
# usage: python3 -I kb/cover.py data/kb data/tok.json FILE [FILE ...] [out=trace.tsv]
#        out= writes a line for every question: file, question, key, thing, concept, station, note, answer, right, level, way
import sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("LIVE", "1")
from exam import Exam
import mark, graph
KNOW = ("no article", "not in the source", "not read", "bond weak", "other value")
ASK = ("name not read", "thing cut", "thing not tried", "no word", "other path", "under the floor", "reader chosen", "said wrong", "reached")
class Cover(Exam):
    def art(s, thing): r = s.kb.t.execute("select id, p0, np from art where title = ?", (thing,)).fetchone(); return r
    def text(s, p0, n): return " ".join(x for p in range(p0, p0 + n) for x in s.kb.sents(p))
    def value(s, obj, val):                           # what a line of the log says as an answer: the thing it points at, or its value
        a = graph.thing(obj) if obj else None; return s.title(a) if a is not None else val      # "#перелік" is a word, not a thing
    def known(s, a, p0, n, f, key):                   # the way of knowledge -> (station or None, note, what the graph says of the concept, is that right)
        E = s.g.execute("select dst, key, p from edge where src = ? and concept = ? order by p desc", (a, f)).fetchall()
        top = E[0] if E and E[0][2] >= 0.5 else None; says = s.said(top[0], top[1]) if top else ""; ok = bool(top) and mark.right(says, key)
        good = [e for e in E if mark.right(s.said(e[0], e[1]), key)]
        if ok: return None, "", says, True
        if good: g = good[0]; return ("bond weak", f"{s.said(g[0], g[1])}: believed at {g[2]:.3f}", says, False) if g[2] < 0.5 else ("other value", f"{says} ({top[2]:.3f}) over {s.said(g[0], g[1])} ({g[2]:.3f})", says, False)
        if any(mark.right(s.value(o, v), key) for o, v in s.g.execute("select obj, val from say where src = ? and concept = ? and sign > 0", (a, f))): return "bond weak", "said, and no bond was made of it", says, False
        other = sorted({c for c, o, v in s.g.execute("select concept, obj, val from say where src = ? and concept != ? and sign > 0", (a, f)) if mark.right(s.value(o, v), key)})
        tail = f"; said of another concept: {', '.join(other)}" if other else ""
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
        if way != "graph": return s.passed(w)
        return ("reached" if mark.right(ans, key) else "said wrong"), ""
    def one(s, q, key, thing, f):                     # -> (station, note, the answer, right, level, way, what the graph says of the pair, is that right)
        ans, level, way, name, paths, tried = s.ask(q); ok = mark.right(ans, key); r = s.art(thing)
        if not r: return "no article", "", ans, ok, level, way, "", None
        st, note, says, good = s.known(r[0], r[1], r[2], f, key)
        if st is None: st, note = s.asked(r[0], f, key, ans, way, name, paths, tried)
        return st, note, ans, ok, level, way, says, good
def table(rows, name):                               # rows: (file, q, key, thing, concept, station, note, answer, right, level, way, says, good)
    n = len(rows); ok = sum(r[8] for r in rows); fact = [r for r in rows if r[9] == "sure"]
    pairs = {}                                       # (thing, concept) -> [what the graph says of it, the verdicts of the keys of its questions]: a labelled pair is counted once
    for r in rows:
        if r[5] != "no article": pairs.setdefault((r[3], r[4]), [r[11], set()])[1].add(bool(r[12]))
    said = [v for v in pairs.values() if v[0]]; good = sum(True in v[1] for v in said); both = sum(len(v[1]) > 1 for v in said)
    print(f"{name}: {n} questions; right {ok}, said as a fact {len(fact)}, wrong of them {sum(not r[8] for r in fact)}")
    if pairs: print(f"  the triples: of {len(pairs)} labelled pairs with an article the graph says a value for {len(said)}; right {good} of them (precision {f'{good / len(said):.3f}' if said else 'none: nothing is said'}); recall {good / len(pairs):.3f}" + (f"; {both} of the right ones are wrong by another key of the same pair" if both else ""))
    else: print("  the triples: no labelled pair has an article")
    by = collections.Counter(r[5] for r in rows); good = collections.Counter(r[5] for r in rows if r[8]); sure = collections.Counter(r[5] for r in rows if r[9] == "sure" and not r[8])
    for head, stages in (("the way of knowledge: the graph does not hold the bond", KNOW), ("the way of the question: the graph holds the bond", ASK)):
        print(f"  {head}: {sum(by[st] for st in stages)}    (the station: questions; answered right all the same; wrong as a fact)")
        for st in stages:
            if by[st]: print(f"    {st:18s} {by[st]:4d}   {good[st]:4d}   {sure[st]:4d}")
    lost = collections.Counter((r[5], r[4]) for r in rows if r[5] != "reached")
    print("  the largest losses by concept: " + "; ".join(f"{st} / {f}: {k}" for (st, f), k in lost.most_common(12)))
if __name__ == "__main__":
    d, tokp = (sys.argv[1:3] + ["", ""])[:2]; files = [a for a in sys.argv[3:] if not a.startswith("out=")]; outs = [a[4:] for a in sys.argv[3:] if a.startswith("out=")]; out = outs[0] if outs else None
    none = [f for f in files if not os.path.isfile(f)]; room = lambda f: bool(f) and not os.path.isdir(f) and os.access(os.path.dirname(os.path.abspath(f)), os.W_OK)      # a file can be written there
    if not files or none or len(outs) > 1 or outs and not room(out) or not os.path.isfile(d + "/kb.sqlite") or not os.path.isfile(tokp): sys.exit("usage: cover.py data/kb data/tok.json FILE [FILE ...] [out=trace.tsv]      the store, the tokenizer and the folder of out= must be there" + (f"\n  no file {none[0]}" if none else ""))
    why = mark.apart(out, files + [tokp], [d]) if out else None      # the trace is not written over a notebook, the tokenizer or a file of the store
    if why: sys.exit(f"cover: {why}: nothing is written")
    read = {f: mark.traced(f, must=True) for f in files}; none = [f for f in files if not read[f]]      # the notebooks are read before the model is opened
    if none: sys.exit(f"{none[0]}: no question")
    qs = [(f,) + r for f in files for r in read[f]]; e = Cover(d, tokp); rows = [r + e.one(*r[1:]) for r in qs]
    for f in files: table([r for r in rows if r[0] == f], f)
    if len(files) > 1: table(rows, "all")
    if out:
        with open(out + ".part", "w", encoding="utf-8") as o:
            for r in rows: o.write("\t".join(str(x) for x in r[:11]) + "\n")
        os.replace(out + ".part", out)                # the report gets its name when it is whole
