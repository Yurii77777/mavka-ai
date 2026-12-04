# exp.py - experience. The model answers, somebody says "good" or "bad" (and maybe what was right), and the links that led
# to the answer grow stronger or weaker. Told once, nothing changes; told five times, the model knows it - and can say why.
#
# An answer of the living graph is a path of links (kb/kb.py, learned):  a word of the question -> a concept -> a bond of a thing.
# The score of a path is a product of its links, and the graph answers only when the product is high. Two links learn:
#   the word link  "зняв" -> режисер: a word of the question names a concept;
#   the ask link   "де" -> a name: the first word of the question says what shape the answer has.
#                  Both are shared by many questions, so this is where the model learns to answer what it was never asked.
#                  The lines go to the log feel(kind, a, b, sign, q, stage). A word link moves by a fifth for every different
#                  question that agreed or disagreed; the same question told again adds nothing: it is one case, not a rule.
#                  (A third link, "this thing is the one that is meant", was tried and dropped: it is not shared, it learned
#                  the things of the lessons by heart and gave wrong facts about their namesakes.)
#                  A word link that holds at its full strength is lent to the neighbours of its word (kb/near.py).
# And the bond itself learns:
#   the bond       Камінний хрест --режисер--> Осика. Experience is one more witness in the log of the graph (kb/graph.py,
#                  who = experience): five times "good" make a testimony for the bond, five times "bad" tear it.
#
# Who is to blame, when the answer was bad:
#   - the right answer is known and a thing of the question has a bond to it: that path was too weak, so its links get a
#     line for (every free word of the question for the concept, the first word for the shape); the word link of the
#     wrong path gets a line against, when its concept is not the right one;
#   - the right answer is not reachable (or not told): the wrong bond itself gets a line against, and so does its word link.
# When the answer was good, the links and the bond that gave it get a line for. A bond that is already full gets no more lines.
#
# The reader of the text learns from the same feedback. Most answers are read from the text, not taken from a bond, and
# there the links are the weights of the reader's signs. Every question that came with its right answer is kept in the
# log told(q, right, stage); "refit" fits the reader again on all of them and saves it apart (reader-exp.npz), so the
# reader of the school stays as it was. "feed" and "retract" end with a refit.
#
# Everything is a stage (exp:NAME) that can be taken back as a whole; the bonds of the touched things are computed anew.
#
# usage: python3 -I kb/exp.py data/kb data/tok.json tell NAME "Хто зняв фільм «Титанік»?" bad "Кемерон"     one word of feedback (good | bad [the right answer])
#        python3 -I kb/exp.py data/kb data/tok.json feed NAME kb/lessons.tsv [10]   questions with right answers, told again until nothing changes (at most 10 times)
#        python3 -I kb/exp.py data/kb data/tok.json why "Хто зняв фільм «Титанік»?"   the answer, its path and what experience says about every link
#        python3 -I kb/exp.py data/kb data/tok.json refit                            fit the reader again on everything that was told with a right answer
#        python3 -I kb/exp.py data/kb data/tok.json retract NAME                     take a stage back
#        python3 -I kb/exp.py data/kb data/tok.json stages
import sys, os, re, time, sqlite3, subprocess, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("LIVE", "1")
from kb import KB
import graph as G
import mark
class Exp:
    def __init__(s, d, tokp):
        G.opened(d).close(); s.kb = KB(d, tokp); s.g = s.kb.graph(); s.g.execute("create table if not exists feel(kind text, a text, b text, sign integer, q text, stage text)")
        s.g.execute("create index if not exists feel_stage on feel(stage)"); s.g.execute("create table if not exists told(q text, right text, stage text)"); s.g.commit(); s.d = d; s.tokp = tokp; s.T = lambda a: s.kb.c.execute("select title from art where id = ?", (a,)).fetchone()[0]
    def keyof(s, b, key): return re.sub(r"\s*\(.*?\)", "", s.T(b)) if b is not None else key
    def hit(s, key, right): return mark.right(key, right)        # the one measure of the project (kb/mark.py)
    def link(s, kind, a, b, sign, q, stage):         # a line for a shared link: one question speaks once for a link, or changes its mind
        if a is None or (kind == "ask" and sign < 0): return 0
        had = s.g.execute("select coalesce(sum(sign), 0) from feel where kind = ? and a = ? and b = ? and q = ?", (kind, a, b, q)).fetchone()[0]
        if had * sign > 0: return 0
        s.g.execute("insert into feel values (?, ?, ?, ?, ?, ?)", (kind, a, b, sign, q, stage)); return 1
    def word(s, t, f, sign, q, stage): return s.link("word", t, f, sign, q, stage)
    def path(s, p, sign, q, stage): return s.word(p["word"], p["concept"], sign, q, stage) + s.link("ask", s.kb._w0, p["shape"], sign, q, stage)
    def bond(s, p, sign, stage):                     # a line of the witness "experience" for a bond of the graph
        a, f, b = p["thing"], p["concept"], p["bond"][0]; o = G.obj(b, p["key"])
        if s.g.execute("select 1 from say where who = 'experience' and stage = ? and src = ? and concept = ? and obj = ? and sign = ?", (stage, a, f, o, sign)).fetchone(): return 0     # a stage says a thing once
        s.g.execute("insert into say values (?,?,?,?,?,?,?,?,?,?)", (a, f, o, p["key"], p["val"], "experience", stage, sign, None, None)); s.touched.add(a); return 1
    def tell(s, q, verdict, right, name):            # -> (the answer, was it good, how many lines were written)
        kb = s.kb; stage = "exp:" + name; kb._paths = []; kb._best = None; kb._cands = None; r = kb.answer(q); used = kb._best; s.touched = set(); n = 0
        good = s.hit(r["key"], right) if right and r else verdict == "good"
        if right and not s.g.execute("select 1 from told where q = ? and stage = ?", (q, stage)).fetchone(): s.g.execute("insert into told values (?, ?, ?)", (q, right, stage))
        if good:
            if used: n += s.path(used, 1, q, stage) + s.bond(used, 1, stage)
        else:
            way = None; tst = kb.titleindex()[1]
            if right:                                # the bonds of a thing of the question that lead to the right answer (a man may be the director and the producer)
                things = kb._cands or kb._wide[:1 if getattr(kb, "_one", False) else 3]
                for a in things:
                    fs = list(dict.fromkeys(f for f, b, key in s.g.execute("select concept, dst, key from edge where src = ? and concept != 'це'", (a,)) if s.hit(s.keyof(b, key), right)))
                    if fs: way = (a, fs); break
            if way:
                a, fs = way; shp = kb.school()[1]
                for f in fs:
                    n += s.link("ask", kb._w0, shp[f], 1, q, stage)
                    for t in kb._qst:
                        if t not in tst[a]: n += s.word(t, f, 1, q, stage)
                if used and used["concept"] not in fs: n += s.word(used["word"], used["concept"], -1, q, stage)
            elif used: n += s.word(used["word"], used["concept"], -1, q, stage) + s.bond(used, -1, stage)
        s.g.commit()
        if s.touched: G.verdicts(s.g); G.bonds(s.g, s.touched)
        if n: kb._felt = None
        return r, good, n
    def feed(s, name, path, times=10):
        qs = [l.rstrip("\n").split("\t") for l in open(path, encoding="utf-8") if l.strip() and not l.startswith("#")]; t0 = time.time()
        for i in range(times):
            ok = wrote = 0
            for q, right in qs:
                r, good, n = s.tell(q, None, right, name); ok += good; wrote += n
            print(f"  time {i + 1}: right {ok}/{len(qs)}, lines written {wrote} [{time.time()-t0:.0f} s]", flush=True)
            if not wrote: break
        s.refit()
    def refit(s):                                    # the reader learns from the same feedback: fitted again on every question that was told with its right answer
        if os.environ.get("NOREFIT"): return           # several stages are taken back in a row: fit once, after the last
        rows = s.g.execute("select q, min(right) from told group by q order by min(rowid)").fetchall(); out = s.d + "/reader-exp.npz"
        if len(rows) < 100:                          # too little to fit a reader on: the reader of the school is used
            if os.path.exists(out): os.remove(out)
            print(f"  the reader: {len(rows)} told questions are too few, the reader of the school is used"); return
        with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False, encoding="utf-8") as f: f.write("".join(f"{q}\t{r}\n" for q, r in rows))
        env = dict(os.environ, LIVE="1")             # the reader learns in the mode it answers in: with the living graph
        r = subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "reader_train.py"), s.d, s.tokp, f.name, "out=reader-exp.npz"], env=env, capture_output=True, text=True)
        os.remove(f.name); print(f"  the reader: fitted again on {len(rows)} told questions; " + (r.stdout.strip().split("\n")[-1] if r.returncode == 0 else "FAILED: " + r.stderr[-300:]))
    def why(s, q):
        kb = s.kb; kb._paths = []; kb._best = None; r = kb.answer(q); p = kb._best
        print(q); print(f"  answer: {r['key'] if r else None} ({r['level'] if r else 'none'})")
        things = kb._cands or kb._wide[:1 if getattr(kb, "_one", False) else 3]
        for a in things:                             # what the model was told not to say: the bonds that experience tore
            for f, o, key, sts in s.g.execute("select concept, obj, min(key), group_concat(distinct stage) from say where who = 'experience' and src = ? and sign < 0 group by concept, obj", (a,)):
                bel = s.g.execute("select p from edge where src = ? and concept = ? and key = ?", (a, f, key)).fetchone()
                print(f"  judged by experience: {s.T(a)} --{f}--> {key}: an answer by it was wrong ({sts}); " + (f"it is believed at {bel[0]:.3f} now" if bel and bel[0] >= 0.5 else "the model does not say it any more"))
        if not p: print("  the answer was read from the text: no bond of the graph gave it"); return
        b = p["bond"]; t, f = p["word"], p["concept"]; o = G.obj(b[0], p["key"])
        print(f"  path: «{t}» -> {f} -> {s.T(p['thing'])} --{f}--> {s.keyof(b[0], p['key'])}")
        rows = s.g.execute("select stage, sum(sign > 0), sum(sign < 0), count(distinct q) from feel where kind = 'word' and a = ? and b = ? group by stage", (t, f)).fetchall(); E = kb.felt()
        print(f"  the word link «{t}» -> {f}: strength now {p['lex']:.2f}; experience moved it by {E['word'].get((t, f), 0.0):+.1f}")
        for st, pos, neg, nq in rows: print(f"      {st}: {pos} lines for, {neg} against, from {nq} different questions")
        if (t, f) in E["lent"]:                      # what the word never learned itself: its neighbours lent it (kb/near.py)
            v, src = E["lent"][(t, f)]; print(f"      lent by the neighbours of «{t}»: {v:+.2f}")
            for a, x, va in src: print(f"        «{a}» (near {x:.2f}) learned {f}: {va:+.1f}")
        print(f"  the ask link «{kb._w0}» -> {p['shape']}: strength now {p['ask']:.2f}; right in {E['ask'].get((kb._w0, p['shape']), 0)} different questions that began so")
        print(f"  the score of the path: {p['v']:.2f} (the graph answers from 0.80)")
        print(f"  the bond: believed at {b[4]:.3f}, {'a fact' if b[2] else 'a doubt'}; who said what about «{f}» of this thing:")
        for _, vals in G.explain(s.g, p["thing"], f):
            for o2, key, bel, ws, orgs in vals:
                print(f"      {s.keyof(G.thing(o2), key)}: {bel:.3f}")
                for org, a, c, mine in orgs: print(f"          the origin «{org}» says it with {c:.3f}, and is right in {a:.4f} of what it says")
                for who, origin, r, sign, stage, mine in ws:
                    reads = any(o_ == origin for o_, *_ in orgs); how_ = ("reads exactly" if reads else "certain") if r is not None and r >= 1.0 else "not checked, weighs nothing" if r is None else f"{'reads right' if reads else 'right'} in {r:.3f}" + (f", {mine:.2f} of it its own word" if mine < 0.9995 else "")
                    told_ = ""
                    if who == "text:read":
                        from read import how
                        told_ = "; the pattern: " + (how(kb.c, p["thing"], f, key) or "?")
                    print(f"          {'for' if sign > 0 else 'against'}: {who} ({stage}), {how_}{told_}")
    def retract(s, name):
        stage = "exp:" + name; srcs = {a for (a,) in s.g.execute("select distinct src from say where stage = ?", (stage,))}
        n1 = s.g.execute("delete from feel where stage = ?", (stage,)).rowcount; n2 = s.g.execute("delete from say where stage = ?", (stage,)).rowcount
        n3 = s.g.execute("delete from told where stage = ?", (stage,)).rowcount; s.g.commit()
        if srcs: G.verdicts(s.g); G.bonds(s.g, srcs | {a for (a,) in s.g.execute("select distinct src from say where who = 'experience' and sign < 0")})
        print(f"stage {stage} taken back: {n1} lines about shared links, {n2} about bonds, {n3} told questions; the bonds of {len(srcs)} things computed anew")
        if n3: s.refit()
    def stages(s):
        for st, kind, n, pos, links in s.g.execute("select stage, kind, count(*), sum(sign > 0), count(distinct a || '>' || b) from feel group by stage, kind"): print(f"{st}: {n} lines about {links} {kind} links ({pos} for, {n - pos} against)")
        for st, n, pos in s.g.execute("select stage, count(*), sum(sign > 0) from say where who = 'experience' group by stage"): print(f"{st}: {n} lines about bonds ({pos} for, {n - pos} against)")
        for st, n in s.g.execute("select stage, count(*) from told group by stage"): print(f"{st}: {n} questions told with their right answers")
        E = s.kb.felt(); print("shared links that hold now:")
        for (t, f), v in sorted(E["ask"].items(), key=lambda x: -x[1]): print(f"  ask: «{t}» -> {f}: right in {v} questions")
        for (t, f), v in sorted(E["word"].items(), key=lambda x: -x[1]):
            if v: print(f"  word: «{t}» -> {f}: {v:+.1f}")
        print(f"links lent to the neighbours of these words (kb/near.py): {len(E['lent'])}")
if __name__ == "__main__":
    d, tokp, cmd = sys.argv[1:4]; e = Exp(d, tokp); a = sys.argv[4:]
    if cmd == "tell":
        r, good, n = e.tell(a[1], a[2], a[3] if len(a) > 3 else None, a[0]); print(f"answer: {r['key'] if r else None}; judged {'good' if good else 'bad'}; lines written: {n}")
    elif cmd == "feed": e.feed(a[0], a[1], int(a[2]) if len(a) > 2 else 10)
    elif cmd == "why": e.why(a[0])
    elif cmd == "retract": e.retract(a[0])
    elif cmd == "refit": e.refit()
    elif cmd == "stages": e.stages()
    else: sys.exit(__doc__ or "tell | feed | why | retract | stages")
