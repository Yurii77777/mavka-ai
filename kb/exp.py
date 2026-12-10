# exp.py - experience. The model answers, somebody says "good" or "bad" (and maybe what was right), and the links that led
# to the answer grow stronger or weaker. A word link moves by a fifth for every different question; a bond gets the
# testimony of the witness "experience" from every lesson that judged an answer by it: a line for each lesson and each
# sign, never two of one lesson with one sign (bond) - and the model can say why.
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
#                  who = experience): an answer by the bond judged "good" is a testimony for it, one judged "bad" a
#                  testimony against it, weighed as the graph measures it (kb/graph.py, verdicts). Every lesson that
#                  judged the bond writes its own line: the bond keeps its support while one such lesson lives.
#
# Who is to blame, when the answer was bad:
#   - the right answer is known and a thing of the question has a bond to it: that path was too weak, so its links get a
#     line for (every free word of the question for the concept, the first word for the shape); the word link of the
#     wrong path gets a line against, when its concept is not the right one;
#   - the right answer is not reachable (or not told): the wrong bond itself gets a line against, and so does its word link.
# When the answer was good, the links and the bond that gave it get a line for.
#
# The reader of the text learns from the same feedback. Most answers are read from the text, not taken from a bond, and
# there the links are the weights of the reader's signs. Every question that came with its right answer is kept in the
# log told(q, right, stage); "refit" fits the reader again on those of them that "feed" answered (the table fed: a stage
# and the last lesson of it that was answered) and saves it apart (reader-exp.npz), so the reader of the school stays as it was. "feed" ends with a refit. The reader of experience answers while its file is
# there (kb/kb.py, reader). With fewer than LEAST questions told there is nothing to fit it on: none is made, and one
# that was there - fitted on lessons since taken back - is removed, and "refit" says so; the reader of the school answers.
# A fit that fails leaves the reader that was there, and the command fails.
#
# The feedback comes in one way: as events "lesson" of the template (kb/typed.py), poured by kb/pour.py. A lesson is a
# question with its right answer (or a verdict on the answer the model gives now) and the stage it belongs to.
# "feed" answers the lessons of a stage again until nothing changes (at most 10 times), then fits the reader again.
# Every line a lesson writes carries the number of its event: a lesson that is withdrawn takes its lines with it.
# What a feed still owes is written down: a line of the witness moves the bonds of its thing at once, and the measures of
# the whole store (the reliabilities, the copies, the extractors: kb/graph.py, renew) only when the feed ends. The thing
# goes into the table owed(src) in the transaction of its lesson, and the table is emptied in the transaction that ends
# the settlement. A feed that was stopped left its things there: the next feed, of any stage, takes them up with its own
# and settles all by the one call, so it ends with the tables an unbroken feed ends with. It cannot know which thing had
# a bond of which concept before the stopped feed, so what was fitted on the kinds is taken away as after a change.
#
# usage: python3 -I kb/exp.py data/kb data/tok.json feed STAGE [10]                  answer the lessons of the stage that were poured, and learn from them
#        python3 -I kb/exp.py data/kb data/tok.json why "Хто зняв фільм «Титанік»?"   the answer, its path and what experience says about every link
#        python3 -I kb/exp.py data/kb data/tok.json refit                            fit the reader again on every lesson with a right answer that was fed
#        python3 -I kb/exp.py data/kb data/tok.json stages
import sys, os, time, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("LIVE", "1")
from kb import KB
import graph as G
import mark, choose
from typed import IS
LEAST = 100                                          # the reader of experience is fitted on so many told questions or more
FED = "select t.q from told t join fed f on f.stage = t.stage where t.right is not null and t.eid <= f.upto"      # the lessons with a right answer that were fed (kb/reader_train.py reads the same, with their keys). No number on either side: nothing is proven, the lesson is not one of them
def fedqs(g): return len({choose.one(q) for q, in g.execute(FED)})      # how many questions they are, counted as the trainer counts its examples (kb/choose.py, one): capitals and spaces do not make another question
PROVEN = "(select max(t.eid) from told t where t.stage = fed.stage and (exists (select 1 from feel where eid = t.eid and stage = t.stage) or exists (select 1 from say where who = 'experience' and eid = t.eid and stage = t.stage)))"
def fedto(g):                                        # fed(stage, upto): the number of the last lesson of the stage that was answered. A store made before the number was kept does not say it.
    if "upto" not in [r[1] for r in g.execute("pragma table_info(fed)")]:      # What is proven there: the last lesson of the stage that wrote a line. Only an answered lesson writes one, and the lessons before it were answered before it.
        # A line counts when its number is the number of a lesson of the stage: a claim of the witness "experience" that was poured as any claim (kb/pour.py) is no lesson and proves nothing. The bound only leaves lessons out
        g.execute("alter table fed add column upto integer"); g.execute("update fed set upto = " + PROVEN); g.commit()      # A lesson after it may have been answered too and written nothing: it waits for the next feed. A stage with no line: nothing proven
def objof(g, a, f, b, key, val, who):                # the value of the bond that was chosen, as the log names it ("1408,3" as it is shown, "1408.3" as it is kept): experience makes no second value beside it
    if b is not None: return G.obj(b, key)           # a bond of the living graph is one value of the stages that are on (kb/graph.py, bonds): shown by its least key and val, said by its witnesses
    rows = g.execute("select obj, group_concat(distinct who) from say where src = ? and concept = ? and sign > 0 and stage not in (select name from stageoff) group by obj having min(key) = ? and min(val) is ?", (a, f, key, val)).fetchall()
    c = [o for o, w in rows if G.thing(o) is None and set(w.split(",")) == set((who or "").split(","))]; return c[0] if len(c) == 1 else None      # two values shown alike and said by the same witnesses: the bond cannot be named, None
class Held:                                          # the connection of experience, as kb/graph.py is given it while a lesson is judged: what the graph would commit there waits for the lesson to be whole
    def __init__(s, g): s.g = g
    def __getattr__(s, n): return getattr(s.g, n)
    def commit(s): pass
class Exp:
    def __init__(s, d, tokp):
        s.g = G.opened(d); s.kb = KB(d, tokp); s.d = d; s.tokp = tokp; s.eid = None; s.T = s.kb.name; s.moved = set()      # experience writes into the graph: its own connection; the model reads through its own
        fedto(s.g); s.q = s.g.execute("select q from source where who = 'experience'").fetchone()[0]      # q: what a verdict "wrong" weighs now (kb/graph.py, verdicts)
    def keyof(s, b, key): return s.kb.label(b) if b is not None else key
    def hit(s, key, right): return mark.right(key, right)        # the one measure of the project (kb/mark.py)
    def link(s, kind, a, b, sign, q, stage):         # a line for a shared link: a lesson speaks once for a link, or changes its mind. Two lessons of one question write a line each; they count as one question (kb/kb.py, felt)
        if a is None or (kind == "ask" and sign < 0): return 0
        had = s.g.execute("select coalesce(sum(sign), 0) from feel where kind = ? and a = ? and b = ? and q = ? and eid is ?", (kind, a, b, q, s.eid)).fetchone()[0]
        if had * sign > 0: return 0
        s.g.execute("insert into feel values (?, ?, ?, ?, ?, ?, ?)", (kind, a, b, sign, q, stage, s.eid)); return 1
    def word(s, t, f, sign, q, stage): return s.link("word", t, f, sign, q, stage)
    def path(s, p, sign, q, stage): return s.word(p["word"], p["concept"], sign, q, stage) + s.link("ask", s.kb._w0, p["shape"], sign, q, stage)
    def bond(s, p, sign, stage):                     # a line of the witness "experience" for a bond of the graph
        a, f, b = p["thing"], p["concept"], p["bond"][0]; o = objof(s.g, a, f, b, p["key"], p["val"], p["bond"][3])
        if o is None or s.g.execute("select 1 from say where who = 'experience' and stage = ? and src = ? and concept = ? and obj = ? and sign = ? and eid is ?", (stage, a, f, o, sign, s.eid)).fetchone(): return 0     # a lesson says a thing once; every lesson that says it owns a line, so the line of one goes with it and the bond keeps the others (the belief counts a witness once: kb/belief.py, pool)
        s.g.execute("insert into say values (?,?,?,?,?,?,?,?,?,?,?)", (a, f, o, p["key"], p["val"], "experience", stage, sign, None, None, s.eid)); s.touched.add(a); return 1
    def tell(s, q, verdict, right, stage, eid):      # one lesson -> (the answer, was it good, how many lines were written)
        kb = s.kb; s.eid = eid; kb._paths = []; kb._best = None; kb._cands = None; r = kb.answer(q); used = kb._best; s.touched = set(); n = 0
        good = s.hit(r["key"], right) if right and r else verdict == "good"
        if good:
            if used: n += s.path(used, 1, q, stage) + s.bond(used, 1, stage)
        else:
            way = None; tst = kb.titleindex()[1]
            if right and kb.school():                # with no school the graph builds no path (kb/kb.py, learned): there is no link to teach. Else the bonds of a thing of the question that lead to the right answer (a man may be the director and the producer)
                things = kb._cands or kb._wide[:1 if getattr(kb, "_one", False) else 3]
                for a in things:
                    fs = list(dict.fromkeys(f for f, b, key in s.g.execute("select concept, dst, key from edge where src = ? and concept != ?", (a, IS)) if s.hit(s.keyof(b, key), right)))
                    if fs: way = (a, fs); break
            if way:
                a, fs = way; shp = kb.school()[1]
                for f in fs:
                    n += s.link("ask", kb._w0, shp[f], 1, q, stage)
                    for t in kb._qst:
                        if t not in tst[a]: n += s.word(t, f, 1, q, stage)
                if used and used["concept"] not in fs: n += s.word(used["word"], used["concept"], -1, q, stage)
            elif used: n += s.word(used["word"], used["concept"], -1, q, stage) + s.bond(used, -1, stage)
        s.moved |= s.touched; s.g.executemany("insert or ignore into owed values (?)", [(a,) for a in s.touched])
        if s.touched: s.judge()                      # the lines of a lesson, the bonds they move and the debt of a settlement are one transaction: a feed that stops leaves all or none,
        s.g.commit()                                 # and the same lesson told again writes what an unbroken feed writes
        if n: kb._felt = None
        return r, good, n
    def judge(s):                                    # the bonds after a lesson wrote a line of the witness. One verdict moves what every verdict "wrong" weighs:
        g = Held(s.g); q = G.verdicts(g)[0]          # then all the bonds with such a verdict are judged again, not only those of this lesson - the bonds are what the log says, in whatever order the lessons came
        far = {a for a, in s.g.execute("select distinct src from say where who = 'experience' and sign < 0")} if q != s.q else set()
        G.bonds(g, s.touched | far); s.q = q
    def feed(s, stage, times=10):                    # the lessons of a stage, told until nothing changes
        if times < 1: sys.exit("the lessons are answered once or more: nothing is fed, nothing is fitted")
        lessons = s.g.execute("select eid, q, right, verdict from told where stage = ? order by rowid", (stage,)).fetchall(); t0 = time.time()
        if not lessons: sys.exit(f"no lesson of the stage «{stage}» was poured")
        s.g.execute("create table if not exists owed(src integer primary key)"); s.moved = {a for a, in s.g.execute("select src from owed")}      # the things a stopped feed left to settle
        if not s.moved: G.keep(s.g)                  # which thing has a bond of which concept, before any lesson moves one: the fits that stand on it go when it changed (kb/graph.py, renew). After a stopped feed that is not known: nothing is kept, and renew takes it as changed
        for i in range(times):
            ok = wrote = 0
            for eid, q, right, verdict in lessons:
                r, good, n = s.tell(q, verdict, right, stage, eid); ok += good; wrote += n
            if i == 0: s.g.execute("insert or replace into fed values (?, ?)", (stage, max((e for e, *_ in lessons if e is not None), default=None))); s.g.commit()      # fed: every lesson of the stage up to this one was answered. A lesson poured later is not, until the stage is fed again
            print(f"  time {i + 1}: right {ok}/{len(lessons)}, lines written {wrote} [{time.time()-t0:.0f} s]", flush=True)
            if not wrote: break
        if s.moved:                                  # a line of the witness was written: what a pour measures after new testimony is measured again here, by the same call (kb/graph.py, settle) -
            G.renew(s.d, s.g, s.moved); s.g.execute("delete from owed"); s.g.commit(); s.moved = set()      # the reliabilities, the copies, the bonds they move, the report of the extractors: a fed store is the store the same log gives when it is settled whole
            s.q = s.g.execute("select q from source where who = 'experience'").fetchone()[0]
        s.refit()
    def refit(s):                                    # the reader learns from the same feedback: fitted again on every question that was told with its right answer
        if os.environ.get("NOREFIT"): return           # several stages are taken back in a row: fit once, after the last
        n = fedqs(s.g); out = s.d + "/reader-exp.npz"
        if n < LEAST:                        # too little to fit a reader of experience on. One that is there was fitted on lessons that were taken back since: it must not go on answering
            had = os.path.exists(out)
            if had: os.remove(out)
            print(f"  the reader: {n} told questions are fewer than {LEAST}, no reader of experience is fitted; " + (f"{out}, fitted on lessons since taken back, is REMOVED; " if had else "there was none; ") + "the reader of the school answers"); return
        env = dict(os.environ, LIVE="1")             # the reader learns in the mode it answers in: with the living graph
        r = subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "reader_train.py"), s.d, s.tokp, "fed", "out=reader-exp.npz"], env=env, capture_output=True, text=True)
        print(f"  the reader: fitted again on {n} told questions; " + (r.stdout.strip().split("\n")[-1] if r.returncode == 0 else "FAILED: " + r.stderr[-300:]))
        if r.returncode: sys.exit(1)                  # the reader that was there stays; the one who called must know
    def why(s, q):
        kb = s.kb; kb._paths = []; kb._best = None; r = kb.answer(q); p = kb._best
        print(q); print(f"  answer: {r['key'] if r else None} ({r['level'] if r else 'none'})")
        things = kb._cands or kb._wide[:1 if getattr(kb, "_one", False) else 3]
        for a in things:                             # what the model was told not to say: the bonds that experience tore
            for f, o, key, sts in s.g.execute("select concept, obj, min(key), group_concat(distinct stage) from say where who = 'experience' and src = ? and sign < 0 group by concept, obj", (a,)):
                bel = s.g.execute("select p from edge where src = ? and concept = ? and key = ?", (a, f, key)).fetchone()
                print(f"  judged by experience: {s.T(a)} --{f}--> {key}: an answer by it was wrong ({sts}); " + (f"it is believed at {bel[0]:.3f} now" if bel and bel[0] >= 0.5 else "the model does not say it any more"))
        if not p: print("  the answer was read from the text: no bond of the graph gave it"); return
        b = p["bond"]; t, f = p["word"], p["concept"]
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
                    print(f"          {'for' if sign > 0 else 'against'}: {who} ({stage}), {how_}")
    def stages(s):
        for st, kind, n, pos, links in s.g.execute("select stage, kind, count(*), sum(sign > 0), count(distinct a || '>' || b) from feel group by stage, kind"): print(f"{st}: {n} lines about {links} {kind} links ({pos} for, {n - pos} against)")
        for st, n, pos in s.g.execute("select stage, count(*), sum(sign > 0) from say where who = 'experience' group by stage"): print(f"{st}: {n} lines about bonds ({pos} for, {n - pos} against)")
        for st, k, n, fed in s.g.execute("select stage, count(right), count(*), sum(exists(select 1 from fed f where f.stage = told.stage and told.eid <= f.upto)) from told group by stage"):
            print(f"{st}: {n} lessons, {k} with the right answer and {n - k} with a verdict alone; {fed} of them were fed")
        E = s.kb.felt(); print("shared links that hold now:")
        for (t, f), v in sorted(E["ask"].items(), key=lambda x: -x[1]): print(f"  ask: «{t}» -> {f}: right in {v} questions")
        for (t, f), v in sorted(E["word"].items(), key=lambda x: -x[1]):
            if v: print(f"  word: «{t}» -> {f}: {v:+.1f}")
        print(f"links lent to the neighbours of these words (kb/near.py): {len(E['lent'])}")
if __name__ == "__main__":
    cmd = sys.argv[3] if len(sys.argv) > 3 else None; a = sys.argv[4:]; need = {"feed": (1, 2), "why": (1, 1), "refit": (0, 0), "stages": (0, 0)}.get(cmd)
    if not need or not need[0] <= len(a) <= need[1] or (cmd == "feed" and len(a) > 1 and not (a[1].isdigit() and int(a[1]) >= 1)):      # the arguments first: the graph is opened, for writing, only by a command that is whole
        sys.exit("usage: exp.py data/kb data/tok.json feed STAGE [times, 1 or more] | why QUESTION | refit | stages")
    none = [x for x in (sys.argv[1] + "/graph.sqlite", sys.argv[1] + "/kb.sqlite", sys.argv[2]) if not os.path.isfile(x)]      # a folder with no store in it gets no graph made by this command (kb/graph.py, opened, makes the file it does not find)
    if none: sys.exit(f"{cmd}: not there: {', '.join(none)}; nothing is opened, nothing is written")
    e = Exp(*sys.argv[1:3])
    if cmd == "feed": e.feed(a[0], int(a[1]) if len(a) > 1 else 10)
    elif cmd == "why": e.why(a[0])
    elif cmd == "refit": e.refit()
    else: e.stages()
