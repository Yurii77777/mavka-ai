# read.py - the school of reading. The cards give a bond for some articles; the text says the same bond in words for far more.
# The first school (kb/teach.py) left one kind of rule: "the nearest year after the word народився". It holds for 28 concepts
# of 78: for the others the nearest name within eight words is too often a wrong one. Yet the first sentence of an article says
# most of it at arm's length: "фільм 2000 року режисера Рідлі Скотта", "(1799, Москва — 1837, Санкт-Петербург)".
#
# Here the store learns patterns of a sentence. A pattern is a cue and where the value stands by it:
#   cue    - a word the text uses about the concept (the words of the school, table cword), or a mark of the sentence: ( —
#   side   - the value stands after the cue or before it
#   reach  - how far: next to the cue, within 2, 4 or 8 words
#   first  - only in the first sentence of the article (its definition), or in any sentence
#   br     - only when the cue stands inside round brackets, or anywhere
#   link   - only when the article itself links to the thing that the value names, or always
# And a value must be a thing of the right kind: the cards show that a director is a person and a place of death is a place,
# so "Заслужений артист України" after a dash is not a place of death.
#
# Nobody writes the patterns. Every pattern that the cues allow is tried on articles whose card gives the concept: four
# of five articles teach, the fifth checks. A pattern is kept when it took the value of the card in PREC of its tries on both
# parts; its rate on the checking part is how much it is believed.
# When the patterns of a concept take different values in one article, the text said two things: the school keeps silent.
# The reading as a whole is checked once more on the fifth part, as if the cards did not give the concept: a pattern is
# judged by the readings it took part in, and one that is right in less than PREC of them does not count. A reading is kept
# when at least one of the patterns that took its value holds.
#
# Then every article is read (read): its owner first (a person, a work, a place - as kb/fill.py tells it), then the patterns
# of the concepts such an owner has, where the graph holds nothing yet from any other witness. What is read becomes
# the stage "read" of the living graph (kb/graph.py) under the witness "text". One reading is one testimony: a bond read
# here is a doubt until another witness (a card, a lead, the teacher, experience) says the same.
# When the model answers (kb/kb.py), a bond that stands on one reading is one link of the path, as strong as its pattern was
# right in the school; so among namesakes a bond of a card outweighs a bond that was only read. READ=0 leaves the read bonds out.
# The stage can be taken back:  python3 -I kb/graph.py data/kb data/tok.json retract read
#
# usage: python3 -I kb/read.py data/kb data/tok.json learn [articles per concept, default 3000]   the patterns -> table pattern
#        python3 -I kb/read.py data/kb data/tok.json read            every article -> table readfact and the stage "read"
#        python3 -I kb/read.py data/kb data/tok.json patterns        the patterns that were kept, by concept
#        python3 -I kb/read.py data/kb data/tok.json why "Гладіатор (фільм)"   what was read about a thing, and by which pattern
import sys, os, re, time, random, sqlite3, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import stem
from teach import kstems, same, guess, ownerof
TOKEN = re.compile(r"\d+(?:[.,]\d+)?|\w+|[()—–]")
MARKS = ("(", "—")                                   # the marks of a sentence that may be a cue
REACH = (1, 2, 4, 8)                                 # how far from the cue a value may stand
PREC = 0.9                                           # a pattern is kept when it is right nine times of ten
SEEN = 20                                            # ... in at least so many right tries on the teaching part
CHECKED = 10                                         # ... and so many tries on the checking part
NPAR = 4                                             # how many paragraphs of an article are read (as in the first school)
KIND = 0.1                                           # a kind of thing is right for a concept when a tenth of the card values are of it
SURE = 0.8                                           # how sure the owner of an article must be when the card does not tell it
def cut(x):                                          # a sentence -> its words and marks, their stems, where each stands, is it inside brackets
    W = []; ST = []; SP = []; BR = []; depth = 0
    for m in TOKEN.finditer(x):
        w = m.group(0)
        if w == ")": depth = max(0, depth - 1); continue
        if w == "–": w = "—"
        W.append(w); ST.append(w if w in MARKS else stem(w)); SP.append((m.start(), m.end())); BR.append(depth > 0)
        if w == "(": depth += 1
    return W, ST, SP, BR
def take(x, W, ST, SP, i, side, sh):                 # the nearest thing of the shape sh on one side of the cue at i -> (text, stems, how far) or None
    n = len(W); rng = range(i + 1, min(n, i + 1 + REACH[-1])) if side > 0 else range(i - 1, max(-1, i - 1 - REACH[-1]), -1)
    for j in rng:
        w = W[j]
        if w in MARKS: continue
        if sh == "year":
            if re.fullmatch(r"1\d{3}|20\d{2}", w): return w, [w], abs(j - i)
        elif sh == "num":
            if w[0].isdigit():
                a = b = j                            # "357 588": the groups of three digits of one number
                while b + 1 < n and re.fullmatch(r"\d{3}", W[b + 1]) and re.fullmatch(r"\d{1,3}", W[a]) and x[SP[b][1]:SP[b + 1][0]] in (" ", " ", " "): b += 1
                v = x[SP[a][0]:SP[b][1]]; return v, kstems(v, "num"), abs(j - i)
        elif sh == "name":
            if w[0].isupper() and len(w) > 2 and j > 0:
                a = b = j
                while b + 1 < n and b - a < 2 and W[b + 1][0].isupper() and (side > 0 or b + 1 < i): b += 1
                while a - 1 > 0 and b - a < 2 and W[a - 1][0].isupper() and (side < 0 or a - 1 > i): a -= 1
                return " ".join(W[a:b + 1]), ST[a:b + 1], (a - i) if side > 0 else (i - b)
        elif w[0].islower() and len(w) > 3: return w, [ST[j]], abs(j - i)
    return None
def samename(a, b):                                  # "Ігорем Усовим" and "Ігор Усов": one name in two cases - every word of the shorter has its like in the longer
    x = re.findall(r"\w+", a.lower()); y = re.findall(r"\w+", b.lower())
    if not x or not y: return False
    if len(x) > len(y): x, y = y, x
    def like(u, v):
        n = 0
        while n < min(len(u), len(v)) and u[n] == v[n]: n += 1
        return n >= max(3, min(len(u), len(v)) - 3)
    return all(any(like(u, v) for v in y) for u in x)
def told(p):                                         # a pattern in words
    c_, t, side, R, f1, b1, l1, prec, n = p
    return (f"{'after' if side > 0 else 'before'} «{t}» " + ("next to it" if R == 1 else f"within {R} words") + (", in the first sentence" if f1 else "") + (", inside brackets" if b1 else "")
            + (", the article links to the thing" if l1 else "") + f" (right in {prec:.0%} of {n} checked)")
def how(c, a, f):                                    # by which pattern the concept f of the thing a was read, in words; None when it was not read
    try: r = c.execute("select val, prec, cue, side, reach, first, br, link from readfact where art = ? and concept = ?", (a, f)).fetchone()
    except sqlite3.OperationalError: return None
    if not r: return None
    n = c.execute("select n from pattern where concept = ? and cue = ? and side = ? and reach = ? and first = ? and br = ? and link = ?", (f,) + r[2:]).fetchone()
    return told((f,) + r[2:] + (r[1], n[0] if n else 0))
class School:
    def __init__(s, d, tokp):
        from kb import KB
        import graph as G
        s.G = G; s.d = d; s.kb = KB(d, tokp); s.c = c = s.kb.c; s.nm = G.Names(d)
        s.off = np.fromfile(d + "/links/off.i64", np.int64); s.dst = np.memmap(d + "/links/dst.i32", dtype=np.int32, mode="r")
        s.SH = dict(c.execute("select name, shape from concept")); s.OW = {}; s.kw = {}
        for c_, o in c.execute("select concept, owner from owner"): s.OW.setdefault(c_, []).append(o)
        for x, o, lp in c.execute("select stem, owner, lp from kindword"): s.kw.setdefault(x, {})[o] = lp
        s.prior = dict(c.execute("select owner, lp from kindprior")); s.tst = s.kb.titleindex()[1]; s.whose = {}
        s.trig = {}
        for c_, t in c.execute("select concept, stem from cword"): s.trig.setdefault(t, []).append(c_)
        for m in MARKS: s.trig[m] = list(s.SH)       # a mark may speak for any concept; the tries decide
        s.have = {}
        for a, f in c.execute("select art, concept from know"): s.have.setdefault(a, set()).add(f)
    def linked(s, a): return set(int(x) for x in s.dst[int(s.off[a]):int(s.off[a + 1])])
    def sents(s, a):                                 # the sentences of the first paragraphs: (is it the first sentence, the sentence)
        p0, np_ = s.c.execute("select p0, np from art where id = ?", (a,)).fetchone(); first = True
        for p in range(p0, p0 + min(np_, NPAR)):
            for x in s.kb.sents(p): yield first, x; first = False
    def owner(s, a):                                 # a person, a work, a place ...: by the concepts of the card, or by the words of the first sentence
        if a not in s.whose:
            mine = [f for f in s.have.get(a, ()) if f in s.OW]; who = ownerof(mine, s.OW) if mine else None
            if who is None:
                x = next((x for _, x in s.sents(a)), ""); o, pr = guess(set([stem(y) for y in re.findall(r"\w+", x)][:40]) - set(s.tst[a]), s.kw, s.prior); who = o if pr >= SURE else ""
            if len(s.whose) > 2_000_000: s.whose.clear()
            s.whose[a] = who
        return s.whose[a]
    def fires(s, a, concepts, kinds, want=None):     # every place where a cue could give a value of a concept: (concept, cue, side, how far, first, br, link, value, stems)
        own = set(s.tst[a]); lk = None
        for first, x in s.sents(a):
            W, ST, SP, BR = cut(x)
            for i, t in enumerate(ST):
                cs = s.trig.get(t)
                if not cs: continue
                for c_ in cs:
                    if c_ not in concepts: continue
                    sh = s.SH[c_]
                    for side in (1, -1):
                        if want is not None and (c_, t, side) not in want: continue
                        e = take(x, W, ST, SP, i, side, sh)
                        if not e or (sh in ("name", "word") and set(e[1]) <= own): continue        # the thing itself is not its own director
                        link = 0; b = None
                        if sh in ("name", "word"):
                            if lk is None: lk = s.linked(a)
                            b, link = s.nm.thing(a, e[0], e[0], lk)
                            if b is not None and c_ in kinds and s.owner(b) not in kinds[c_]: continue      # a thing of a wrong kind, or of a kind nobody can tell ("XVII століття")
                        yield c_, t, side, e[2], first, BR[i], link, e[0], e[1], b
    def decide(s, a, ask, P, kinds, want):           # read the concepts ask of the article a -> ({concept: (how sure, value, thing, the best pattern, all the patterns that took the value)}, concepts where the text said two things)
        got = {}; used = set()
        for c_, t, side, far, first, br, link, val, st, b in s.fires(a, ask, kinds, want):
            sh = s.SH[c_]
            for p in P[(c_, t, side)]:
                if p in used or far > p[3] or (p[4] and not first) or (p[5] and not br) or (p[6] and not link): continue
                used.add(p)                          # as in the school: the first place where a pattern works is its answer
                vs = got.setdefault(c_, [])
                for v in vs:                         # the same value again: the same thing, the same number, the same name in another form
                    if (b is not None and b == v[2]) or (sh in ("year", "num") and st == v[4]) or (sh in ("name", "word") and v[2] is None and b is None and samename(val, v[1])):
                        v[5].add(p)
                        if p[7] > v[0]: v[0] = p[7]; v[3] = p
                        break
                else: vs.append([p[7], val, b, p, st, {p}])
        # when the patterns take different values, the text said two things and the school keeps silent
        return {c_: tuple(vs[0][:4]) + (vs[0][5],) for c_, vs in got.items() if len(vs) == 1}, [c_ for c_, vs in got.items() if len(vs) > 1]
    def learn(s, cap=3000):
        t0 = time.time(); c = s.c; random.seed(1); byc = {}; key = {}
        for a, f, k in c.execute("select art, concept, key from know"):
            if f in s.SH: byc.setdefault(f, []).append(a); key[(a, f)] = k
        sample = set()
        for f, arts in byc.items(): sample.update(random.sample(arts, min(cap, len(arts))))
        sample = sorted(sample); print(f"the school of reading: {len(sample)} articles with cards, {len(s.SH)} concepts", flush=True)
        # what kind of thing a concept points at: the kinds of the things its card values name
        kc = {f: collections.Counter() for f, sh in s.SH.items() if sh in ("name", "word")}
        for f in kc:
            for a in random.sample(byc.get(f, []), min(1200, len(byc.get(f, [])))):
                if s.owner(a) not in s.OW.get(f, ()): continue             # only the cards of the owners of the concept: "автор" on the card of a coat of arms is another thing
                b, _ = s.nm.thing(a, key[(a, f)], key[(a, f)], s.linked(a))
                if b is not None: kc[f][s.owner(b) or "?"] += 1
        kinds = {}
        for f, cn in kc.items():
            known = sum(v for k, v in cn.items() if k != "?")
            if known >= 50: kinds[f] = {k for k, v in cn.items() if k != "?" and v >= KIND * known}
        print(f"  the kinds of things: {len(kinds)} concepts point at things of a known kind  [{time.time()-t0:.0f}s]", flush=True)
        fired = [collections.Counter(), collections.Counter()]; right = [collections.Counter(), collections.Counter()]
        for n, a in enumerate(sample):
            who = s.owner(a); mine = {f for f in s.have.get(a, ()) if who in s.OW.get(f, ())}      # a concept is taught on the articles of its owners, as it will be read
            part = int(a % 5 == 0); done = set(); ks = {}
            for c_, t, side, far, first, br, link, val, st, b in s.fires(a, mine, kinds):
                sh = s.SH[c_]
                if c_ not in ks: ks[c_] = (kstems(key[(a, c_)], sh), s.nm.thing(a, key[(a, c_)], key[(a, c_)], s.linked(a))[0] if sh in ("name", "word") else None)
                # the text took the value of the card: the same words, or the same thing under another form of its name ("Ігорем Усовим" - Ігор Усов)
                ok = same(st, ks[c_][0], sh) or (sh in ("name", "word") and ((b is not None and b == ks[c_][1]) or samename(val, key[(a, c_)])))
                for R in REACH:
                    if far > R: continue
                    for f1 in ((0, 1) if first else (0,)):
                        for b1 in ((0, 1) if br else (0,)):
                            for l1 in ((0, 1) if link else (0,)):
                                p = (c_, t, side, R, f1, b1, l1)
                                if p in done: continue                   # the first place where a pattern works is its answer
                                done.add(p); fired[part][p] += 1; right[part][p] += ok
            if n % 20000 == 0 and n: print(f"  {n} articles read  [{time.time()-t0:.0f}s]", flush=True)
        kept = []
        for p, k in right[0].items():
            if k < SEEN or k < PREC * fired[0][p]: continue
            if fired[1][p] < CHECKED or right[1][p] < PREC * fired[1][p]: continue
            kept.append(p + (right[1][p] / fired[1][p], fired[1][p]))
        # a pattern that a wider one covers with the same or a better rate says nothing new
        def covers(q, p): return q[:3] == p[:3] and q[3] >= p[3] and q[4] <= p[4] and q[5] <= p[5] and q[6] <= p[6] and q != p
        byk = collections.defaultdict(list)
        for p in kept: byk[p[:3]].append(p)
        kept = [p for p in kept if not any(covers(q, p) and q[7] >= p[7] for q in byk[p[:3]])]
        c.executescript("drop table if exists pattern; create table pattern(concept text, cue text, side integer, reach integer, first integer, br integer, link integer, prec real, n integer);"
                        "drop table if exists valkind; create table valkind(concept text, kind text);")
        c.executemany("insert into pattern values (?,?,?,?,?,?,?,?,?)", kept); c.executemany("insert into valkind values (?,?)", [(f, k) for f, ks_ in kinds.items() for k in ks_]); c.commit()
        # The whole reading is checked once more on the articles that did not teach: every concept of the card is read as if
        # the card did not give it. A concept is read later only when the reading as a whole is right in PREC of its answers.
        P, _ = s.pats(); want = set(P); said = collections.Counter(); ok_ = collections.Counter(); of = collections.Counter(); two = collections.Counter(); use = collections.Counter(); useok = collections.Counter(); seen = []
        for a in sample:
            if a % 5: continue
            who = s.owner(a); mine = {f for f in s.have.get(a, ()) if who in s.OW.get(f, ())}
            got, conflict = s.decide(a, mine, P, kinds, want)
            for f in mine: of[f] += 1
            for f in conflict: two[f] += 1
            for f, (prec, val, b, p, sup) in got.items():
                sh = s.SH[f]; k = key[(a, f)]; said[f] += 1
                r_ = same(kstems(val, sh) if sh in ("year", "num") else [stem(w) for w in re.findall(r"\w+", val)], kstems(k, sh), sh) or (sh in ("name", "word") and ((b is not None and b == s.nm.thing(a, k, k, s.linked(a))[0]) or samename(val, k)))
                ok_[f] += r_; seen.append((f, sup, r_))
                for q in sup: use[q] += 1; useok[q] += r_
        # a pattern is judged once more as it is used: by the readings it took part in, where the text did not say two things
        good = {p for p in use if use[p] >= CHECKED and useok[p] >= PREC * use[p]}
        c.executescript("drop table if exists readcheck; create table readcheck(concept text, said integer, right integer, of integer, two integer);"
                        "drop table if exists patuse; create table patuse(concept text, cue text, side integer, reach integer, first integer, br integer, link integer, said integer, right integer, good integer);")
        c.executemany("insert into readcheck values (?,?,?,?,?)", [(f, said[f], ok_[f], of[f], two[f]) for f in said])
        c.executemany("insert into patuse values (?,?,?,?,?,?,?,?,?,?)", [p[:7] + (use[p], useok[p], int(p in good)) for p in use]); c.commit()
        gs = collections.Counter(); go = collections.Counter()
        for f, sup, r_ in seen:                      # a reading is kept when one of its patterns holds
            if sup & good: gs[f] += 1; go[f] += r_
        print(f"  the whole reading on the checking part: {len(good)} of {len(use)} patterns hold in the readings they took part in")
        print(f"    concept: right / said by all the patterns -> by those that hold (of the cards that have the concept); the text said two things")
        for f in sorted(said, key=lambda f: -said[f]): print(f"    {f}: {ok_[f]}/{said[f]} = {ok_[f]/said[f]:.0%} -> " + (f"{go[f]}/{gs[f]} = {go[f]/gs[f]:.0%}" if gs[f] else "nothing") + f" (of {of[f]}); {two[f]}")
        cs = collections.Counter(p[0] for p in kept); old = {f for (f,) in c.execute("select distinct concept from rule")}
        print(f"  patterns tried: {len(fired[0])}; kept: {len(kept)} for {len(cs)} concepts ({len(set(cs) - old)} of them had no rule of the first school)  [{time.time()-t0:.0f}s]")
        s.patterns()
    def pats(s):
        P = collections.defaultdict(list)
        for p in s.c.execute("select concept, cue, side, reach, first, br, link, prec, n from pattern"): P[p[:3]].append(p)
        kinds = {}
        for f, k in s.c.execute("select concept, kind from valkind"): kinds.setdefault(f, set()).add(k)
        return P, kinds
    told = staticmethod(lambda p: told(p))
    def patterns(s):
        P, kinds = s.pats(); byc = collections.defaultdict(list)
        for ps in P.values():
            for p in ps: byc[p[0]].append(p)
        for f in sorted(byc, key=lambda f: -sum(p[8] for p in byc[f])):
            print(f"  {f} ({s.SH[f]}" + (", a thing of the kind: " + ", ".join(sorted(kinds[f])) if f in kinds else "") + f"): {len(byc[f])} patterns")
            for p in sorted(byc[f], key=lambda p: -p[8])[:4]: print("      " + s.told(p))
    def read(s):
        t0 = time.time(); c = s.c; P, kinds = s.pats(); want = set(P); G = s.G
        if not P: sys.exit("no patterns: run learn first")
        try: good = set(c.execute("select concept, cue, side, reach, first, br, link from patuse where good = 1"))
        except sqlite3.OperationalError: sys.exit("no check of the reading: run learn again")
        bycon = {p[0] for p in good}
        # what the graph already holds from any other witness (a card, the first school, a lead, the teacher) is not read again
        g0 = G.opened(s.d); old = set(g0.execute("select distinct src, concept from say where stage != 'read'")); g0.close()
        c.executescript("drop table if exists readfact; create table readfact(art integer, concept text, val text, prec real, cue text, side integer, reach integer, first integer, br integer, link integer);")
        rows = []; say = []; nart = 0; silent = 0; stat = collections.Counter(); arts = [a for (a,) in c.execute("select id from art")]
        for n, a in enumerate(arts):
            who = s.owner(a)
            if n % 100000 == 0 and n: print(f"  {n} articles read, {sum(stat.values())} bonds  [{time.time()-t0:.0f}s]", flush=True)
            if not who: continue
            ask = {f for f in bycon if who in s.OW.get(f, ()) and (a, f) not in old}
            if not ask: continue
            got, conflict = s.decide(a, ask, P, kinds, want); silent += len(conflict)
            # a reading is kept when one of the patterns that took the value holds; it is told by the best of them
            got = {c_: (v, max((q for q in v[4] if q[:7] in good), key=lambda q: q[7], default=None)) for c_, v in got.items()}
            got = {c_: (q[7], v[1], v[2], q) for c_, (v, q) in got.items() if q is not None}
            if not got: continue
            nart += 1
            for c_, (prec, val, b, p) in got.items():
                rows.append((a, c_, val, prec) + p[1:7]); o = G.obj(b, val); stat[c_] += 1
                say.append((a, c_, o, val, val, "text", "read", 1))     # one reading is one testimony, a doubt: it becomes a fact when a card, a lead, the teacher or experience says the same
            if len(rows) > 200000: c.executemany("insert into readfact values (?,?,?,?,?,?,?,?,?,?)", rows); rows = []
        c.executemany("insert into readfact values (?,?,?,?,?,?,?,?,?,?)", rows); c.execute("create index readfact_art on readfact(art)"); c.commit()
        print(f"read in {time.time()-t0:.0f}s: {sum(stat.values())} bonds for {nart} articles of {len(arts)}; silent {silent} times, where the text said two things", flush=True)
        for f, k in stat.most_common(): print(f"  {f}: {k}")
        g = G.opened(s.d); touched = G.restage(g, "read", say); G.bonds(g, touched)
        print(f"the stage read: {len(say)} lines in the log, the bonds of {len(touched)} things computed anew  [{time.time()-t0:.0f}s]")
    def why(s, title):
        for a, t in s.c.execute("select id, title from art where title = ?", (title,)).fetchall():
            print(f"{t}: the owner is «{s.owner(a) or 'not known'}»")
            for f, val in s.c.execute("select concept, val from readfact where art = ?", (a,)): print(f"    {f} -> {val}: read {how(s.c, a, f)}")
if __name__ == "__main__":
    d, tokp, cmd = sys.argv[1:4]; sc = School(d, tokp)
    if cmd == "learn": sc.learn(int(sys.argv[4]) if len(sys.argv) > 4 else 3000)
    elif cmd == "read": sc.read()
    elif cmd == "patterns": sc.patterns()
    elif cmd == "why": sc.why(sys.argv[4])
