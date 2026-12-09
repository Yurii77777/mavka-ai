# exam.py - an exam: how many answers are right, and where the wrong ones were lost.
#
# The measure is kb/mark.py. A question file is typed: "question <tab> key". Every question is answered as a user would be
# answered (LIVE=1: the living graph, experience, the reader), and for every question the way of the answer is looked at
# stage by stage. The right bond of a question is found by the key itself: a bond of a thing that carries the name read
# from the question, whose value is right by the key. Nothing is labelled by hand, so the table can be made for any file.
#
# The stages, in the order of the way (kb/kb.py: byname, learned, answer). A wrong answer is counted at the first stage
# that lost the right bond:
#   no name        no name of a thing was read from the question, and no thing was tried in another way
#   no bond        no thing that carries the name, and no thing that was tried, has a bond with a right value
#   name in part   the same, and the question writes a title in «» of which the name read is only a part ("Один" of
#                  «Один удома»): the whole title is not in the book of names, the things asked are those of another name
#   thing cut      a thing with the right bond carries the name, but in under 5% of its uses: cut before the choice
#   thing not tried  the thing stayed, but was not among those whose bonds are tried (the context chose another, or its rank)
#   bond weak      the right bond is believed under a half: it is not said
#   other value    the thing has another value of the same concept that is believed more: only the most believed is said
#   no word        no word of the question leads to the concept of the right bond
#   other concept  the right bond was a path, and a path to another concept of the same thing won
#   other thing    the right bond was a path, and a path of another thing won
#   under the floor  the right path was the best one, but under the floor of the graph (0.8): the reader answered
#   reader chosen  the right path was the best one, and the choice (kb/choose.py) held the reader likelier right: no floor is asked there
#   said wrong     the right path won and the answer is still wrong by the key (the name of the thing is written another way)
# When the graph did not answer, the reader did; for a wrong answer it is also told whether the right word was among the
# 40 candidates of the reader ("the reader had it") or not.
# What the table cannot see: the right bond is found by its value alone, so a bond of another concept or of another
# thing with a right value passes for it (the director of a film who also plays in it; a man born and dead in one
# city), and a right answer written in a way the key does not hold is a loss. A file that names the thing and the
# concept of every question has no such doubt: kb/cover.py follows the bond by the labels.
#
# usage: python3 -I kb/exam.py data/kb data/tok.json FILE [FILE ...] [out=answers.tsv]
#        prints, for every file and for all of them: right of all, said as a fact, wrong of the facts, and the table of losses;
#        out= writes a line for every question: file, question, key, answer, right, level, way, stage of the loss, a note, ms
import sys, os, re, collections, time, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("LIVE", "1")
from kb import KB
import mark
from typed import IS
STAGES = ("no name", "name in part", "no bond", "thing cut", "thing not tried", "bond weak", "other value", "no word", "other concept", "other thing", "under the floor", "reader chosen", "said wrong")
class Exam:
    def __init__(s, d, tokp): s.kb = KB(d, tokp); s.g = s.kb.graph()
    def title(s, a): return s.kb.label(a)
    def said(s, b, key): return s.title(b) if b is not None else key      # what a bond says as an answer: the thing it leads to, or its value
    def ask(s, q):                                    # the question answered as a user is answered -> (the answer, level, way, the name read, the paths, the things tried)
        kb = s.kb; kb._paths = []; kb._best = None; kb._name = None; kb._tried = []; t0 = time.perf_counter(); r = kb.answer(q); s.ms = (time.perf_counter() - t0) * 1000
        way = "graph" if r and r.get("bond") else "reader" if r else "nothing"; s.sides = r.get("sides") if r else None      # the two sides, when the choice answered
        return (r["key"] if r else ""), (r["level"] if r else "none"), way, kb._name, list(kb._paths), list(kb._tried)
    def had(s, q, key):                               # was a right word among the candidates of the reader?
        c = s.kb.answer(q, raw=True); return bool(c) and any(mark.right(c[2][k], key) for k in c[0])
    def one(s, q, key):                               # -> (the answer, right, level, way, stage of the loss, note)
        ans, level, way, name, paths, tried = s.ask(q); ok = mark.right(ans, key)
        ms = s.ms
        if ok: return ans, ok, level, way, "", "", ms
        stage, note = s.lost(key, name, paths, tried, way)
        if stage == "no bond":
            whole = [mark.words(t) for t in re.findall(r"«([^»]+)»", q)]; sp = mark.words(name[0]) if name else []
            if sp and whole and sp not in whole and any(len(sp) < len(t) and any(t[i:i + len(sp)] == sp for i in range(len(t))) for t in whole): stage = "name in part"
        if way != "graph":                            # the reader answered, or nobody: was the right word among its candidates?
            note += ("; " if note else "") + ("the reader had it" if s.had(q, key) else "the reader did not have it")
        return ans, ok, level, way, stage, note, ms
    def passed(s, w):                                 # the right path was the best one and the reader answered: by the floor, or by the choice -> (stage, note)
        if not getattr(s, "sides", None): return "under the floor", f"the path scored {w['v']:.2f}"
        g, r = s.sides["graph"], s.sides["reader"]; return "reader chosen", f"the path scored {w['v']:.2f}; right by the choice: the graph {g[1] if g else 0.0:.2f}, the reader {r[1] if r else 0.0:.2f}"
    def lost(s, key, name, paths, tried, way):        # the first stage that lost the right bond -> (stage, note)
        if not name and not tried: return "no name", ""
        span, every, kept = name or ("", [], []); kept_ = {a for a, _ in kept}; total = sum(k for _, k in every) or 1; gold = []
        for a in dict.fromkeys([a for a, _ in every] + tried):
            for f, b, k, p in s.g.execute("select concept, dst, key, p from edge where src = ? and concept != ?", (a, IS)):
                if mark.right(s.said(b, k), key): gold.append((a, f, b, k, p))
        if not gold: return "no bond", f"«{span}»: {len(every)} things carry the name" if name else "no name was read; the things tried are those the search found"
        share = {a: k / total for a, k in every}; tell = lambda a: f"{s.title(a)} ({share.get(a, 0.0):.3f} of the uses of «{span}»)"
        mine = [x for x in gold if x[0] in tried]
        if not mine:
            stay = [x for x in gold if x[0] in kept_]
            return ("thing not tried", tell(stay[0][0])) if stay else ("thing cut", tell(max(gold, key=lambda x: share.get(x[0], 0.0))[0]))
        strong = [x for x in mine if x[4] >= 0.5]
        if not strong: x = max(mine, key=lambda x: x[4]); return "bond weak", f"{s.title(x[0])} --{x[1]}--> {s.said(x[2], x[3])}: believed at {x[4]:.3f}"
        won = [p for p in paths if any(p["thing"] == a and p["concept"] == f and mark.right(s.said(p["bond"][0] if p["bond"] else None, p["key"]), key) for a, f, b, k, _ in strong)]
        if not won:
            top = lambda a, f: s.g.execute("select dst, key, p from edge where src = ? and concept = ? order by p desc limit 1", (a, f)).fetchone()
            for a, f, b, k, p in strong:
                t = top(a, f)
                if not mark.right(s.said(t[0], t[1]), key): return "other value", f"{s.title(a)} --{f}--> {s.said(t[0], t[1])} ({t[2]:.3f}) over {s.said(b, k)} ({p:.3f})"
            a, f, b, k, p = strong[0]; return "no word", f"{s.title(a)} --{f}--> {s.said(b, k)}"
        w = max(won, key=lambda p: p["v"]); top = max(paths, key=lambda p: p["v"])        # of the paths that score alike the first stays, as in kb.learned
        if top is w: return s.passed(w) if way != "graph" else ("said wrong", "")
        if top["thing"] == w["thing"]: return "other concept", f"{top['concept']} ({top['v']:.2f}) over {w['concept']} ({w['v']:.2f})"
        return "other thing", f"{s.title(top['thing'])} --{top['concept']}--> ({top['v']:.2f}) over {s.title(w['thing'])} --{w['concept']}--> ({w['v']:.2f})"
def table(rows, name):                               # rows: (file, q, key, answer, right, level, way, stage, note, ms)
    n = len(rows); ok = sum(r[4] for r in rows); fact = [r for r in rows if r[5] == "sure"]; bad = [r for r in rows if not r[4]]
    print(f"{name}: right {ok}/{n}; said as a fact {len(fact)}, wrong of them {sum(not r[4] for r in fact)}; weak keys {sum(mark.weak(r[2]) for r in rows)}")
    by = collections.Counter((r[7], r[5] == "sure") for r in bad); had = collections.Counter(r[7] for r in bad if r[8].endswith("the reader had it"))
    for w in ("graph", "reader"):
        t = [r[9] for r in rows if r[6] == w]
        if t: print(f"  the {w} answered {len(t)}: right {sum(r[4] for r in rows if r[6] == w)}; the time of a question, the middle one: {statistics.median(t):.0f} ms")
    if not bad: return
    print(f"  where the {len(bad)} wrong answers were lost (as a fact / not as a fact; of all: the reader had the right word among its candidates):")
    for st in STAGES:
        if by[(st, True)] + by[(st, False)]: print(f"    {st:16s} {by[(st, True)] + by[(st, False)]:4d}   ({by[(st, True)]} / {by[(st, False)]}; the reader had it: {had[st]})")
if __name__ == "__main__":
    d, tokp = (sys.argv[1:3] + ["", ""])[:2]; files = [a for a in sys.argv[3:] if not a.startswith("out=")]; outs = [a[4:] for a in sys.argv[3:] if a.startswith("out=")]; out = outs[0] if outs else None
    none = [f for f in files if not os.path.isfile(f)]; room = lambda f: bool(f) and not os.path.isdir(f) and os.access(os.path.dirname(os.path.abspath(f)), os.W_OK)      # a file can be written there
    if not files or none or len(outs) > 1 or outs and not room(out) or not os.path.isfile(d + "/kb.sqlite") or not os.path.isfile(tokp): sys.exit("usage: exam.py data/kb data/tok.json FILE [FILE ...] [out=answers.tsv]      the store, the tokenizer and the folder of out= must be there" + (f"\n  no file {none[0]}" if none else ""))
    why = mark.apart(out, files + [tokp], [d]) if out else None      # the answers are not written over a notebook, the tokenizer or a file of the store
    if why: sys.exit(f"exam: {why}: nothing is written")
    read = {f: mark.read(f) for f in files}; none = [f for f in files if not read[f]]      # the notebooks are read before the model is opened
    if none: sys.exit(f"{none[0]}: no question")
    qs = [(f, q, k) for f in files for q, k in read[f]]; e = Exam(d, tokp); rows = []
    for f, q, k in qs: rows.append((f, q, k) + e.one(q, k))
    for f in files: table([r for r in rows if r[0] == f], f)
    if len(files) > 1: table(rows, "all")
    if out:
        with open(out + ".part", "w", encoding="utf-8") as o:
            for r in rows: o.write("\t".join(str(x) for x in r[:9]) + f"\t{r[9]:.0f}\n")
        os.replace(out + ".part", out)                # the report gets its name when it is whole
