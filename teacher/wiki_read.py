# wiki_read.py - a tool of the teacher: the school of reading. The cards give a bond for some articles; the text says the same bond in words for far more.
# The first school (teacher/wiki_school.py) left one kind of rule: "the nearest year after the word народився". It holds for 28 concepts
# of 78: for the others the nearest name within eight words is too often a wrong one. Yet the first sentence of an article says
# most of it at arm's length: "фільм 2000 року режисера Рідлі Скотта", "(1799, Москва — 1837, Санкт-Петербург)".
#
# Here the store learns patterns of a sentence. A pattern is a cue and where the value stands by it:
#   cue    - a word the text uses about the concept (the words the model learned, kb/school.py, table cword), or a mark of the sentence: ( —
#   side   - the value stands after the cue or before it
#   reach  - how far: next to the cue, within 2, 4 or 8 words
#   first  - only in the first sentence of the article (its definition), or in any sentence
#   br     - only when the cue stands inside round brackets, or anywhere
#   link   - only when the article itself links to the thing that the value names, or always
# And a value must be a thing of the right kind: the cards show that a director is a person and a place of death is a place,
# so "Заслужений артист України" after a dash is not a place of death.
#
# Nobody writes the patterns. Every pattern that the cues allow is tried on articles whose card gives the concept: four
# of five articles teach, the fifth checks. How much a pattern is believed alone is the rate of its checks (kb/belief.py:
# right + 1 of tries + 2, so a pattern that was checked little is trusted little). A pattern is kept when it is believed at
# PREC on both parts. Then it is checked where it is used: as the voice of the text for a value, among the other patterns
# that took the same value. That belief goes with every value it reads.
#
# Then every article is read (read): its owner first (a person, a work, a place - as teacher/wiki_fill.py tells it), then
# the patterns of the concepts such an owner has. Every value a pattern takes is written as a claim of the witness "text"
# in the stage "read" (an event of kb/typed.py), as reliable as the pattern. The school decides nothing: when the patterns
# take two values, both are said, and the graph weighs them with what the cards and the other witnesses say (kb/belief.py).
# A reading that agrees with a card makes the bond stronger; one that disagrees makes it weaker.
#
# The check of the whole reading (learn prints it): on articles that taught nothing, the concepts of the card are read as
# if the card did not give them. The value believed most is compared with the card: of the readings believed at 0.9, nine
# of ten must be right. This is how the mathematics is checked against the facts.
#
# The tables (pattern, valkind, readcheck, readfact) stand on the desk of the teacher (teacher/wiki.py, desk).
# The stage can be left out or let back (kb/graph.py off read | on read), or taken back (teacher/withdraw.py).
#
# usage: python3 -I teacher/wiki_read.py data/kb data/tok.json learn [articles per concept, default 3000]   the patterns -> table pattern
#        python3 -I teacher/wiki_read.py data/kb data/tok.json read data/events/ukwiki/read.jsonl          every article -> table readfact and the claims of the stage "read"
#        python3 -I teacher/wiki_read.py data/kb data/tok.json patterns        the patterns that were kept, by concept
#        python3 -I teacher/wiki_read.py data/kb data/tok.json why "Гладіатор (фільм)"   what was read about a thing, and by which pattern
import sys, os, re, time, random, sqlite3, collections, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wiki
import numpy as np
from common import stem
from school import kstems
from wiki_school import same, guess, ownerof
from typed import event
import belief as B
TOKEN = re.compile(r"\d+(?:[.,]\d+)?|\w+|[()—–]")
MARKS = ("(", "—")                                   # the marks of a sentence that may be a cue
REACH = (1, 2, 4, 8)                                 # how far from the cue a value may stand
PREC = 0.9                                           # a pattern is kept when it is believed at least so much on both parts
MORE = 20000                                         # cards of a concept outside the sample of the school that only check the voices
TIES = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0)     # how tied the votes of two patterns must be to make them one witness: the school picks one (see learn)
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
    c_, t, side, R, f1, b1, l1, prec, n = p[:9]
    return (f"{'after' if side > 0 else 'before'} «{t}» " + ("next to it" if R == 1 else f"within {R} words") + (", in the first sentence" if f1 else "") + (", inside brackets" if b1 else "")
            + (", the article links to the thing" if l1 else "") + f" (believed at {prec:.3f}" + (f": alone {p[9]:.3f} after {n} checks, as the voice of the text {p[10]} times)" if len(p) > 10 else ")"))
def how(c, a, f, val=None):                          # by which pattern the concept f of the thing a was read, in words; None when it was not read
    try: r = c.execute("select val, prec, cue, side, reach, first, br, link from readfact where art = ? and concept = ? and (? is null or val = ?) order by prec desc", (a, f, val, val)).fetchone()
    except sqlite3.OperationalError: return None
    if not r: return None
    n = c.execute("select n, alone, spoke from pattern where concept = ? and cue = ? and side = ? and reach = ? and first = ? and br = ? and link = ?", (f,) + r[2:]).fetchone()
    return told((f,) + r[2:] + ((r[1],) + n if n else (r[1], 0)))
def alike(val, key, sh):                             # one value in two writings: the same number, or the same name in another case
    if sh in ("year", "num"): return kstems(val, sh) == kstems(key, sh)
    return samename(val, key)
# The label model of the reading (docs/labelmodel.md). The patterns of a concept are witnesses of a value, and they depend
# on one another: many read the same sentence. Two patterns whose votes are tied (the correlation of their votes over the
# values, no card is looked at) are one witness; so the patterns fall into groups. Inside a group one pattern speaks, the
# one believed most alone. The groups are independent witnesses: their weights add up (kb/belief.py).
def groups(votes, qs, tie):                          # votes: the patterns that took a value, for every value of a concept; qs: its patterns -> {pattern: group}
    ix = {q: i for i, q in enumerate(qs)}; m = len(qs); par = list(range(m)); C = np.zeros((m, m))
    if votes and m > 1:
        L = np.zeros((len(votes), m), np.float32)
        for n, ps in enumerate(votes): L[n, [ix[q] for q in ps]] = 1
        with np.errstate(all="ignore"): C = np.abs(np.nan_to_num(np.corrcoef(L.T)))     # a pattern that never voted is tied with nobody
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for i in range(m):
        for j in range(i + 1, m):
            if C[i, j] >= tie: par[find(i)] = find(j)
    return {q: find(ix[q]) for q in qs}
def voices(ps, grp, alone):                          # of the patterns ps that took a value, the one that speaks for every group
    top = {}
    for q in ps:
        g = grp[q]
        if g not in top or alone[q] > alone[top[g]]: top[g] = q
    return list(top.values())
def blind(votes, qs, rounds=300):                    # the accuracies of the patterns learned with no card (Snorkel's generative model, the patterns independent given the truth)
    # A value is true or false, nobody says which. A pattern votes for a true value at one rate and for a false one at
    # another; the rates and the share of true values are those under which the votes seen are most likely (EM).
    # -> a function: the patterns that took a value -> the probability that it is true
    ix = {q: i for i, q in enumerate(qs)}; L = np.zeros((len(votes), len(qs)))
    for n, ps in enumerate(votes): L[n, [ix[q] for q in ps]] = 1
    mu = L.mean(0); a = np.clip(mu * 1.5, 0.02, 0.98); b = np.clip(mu * 0.5, 0.01, 0.97); pi = 0.7           # the start: a true value draws more votes than a false one
    for _ in range(rounds):
        la = np.log(pi) + L @ np.log(a) + (1 - L) @ np.log(1 - a); lb = np.log(1 - pi) + L @ np.log(b) + (1 - L) @ np.log(1 - b)
        g = 1 / (1 + np.exp(np.clip(lb - la, -50, 50))); pi = min(0.999, max(0.001, float(g.mean())))
        a = np.clip((g @ L + 1) / (g.sum() + 2), 1e-3, 1 - 1e-3); b = np.clip(((1 - g) @ L + 1) / ((1 - g).sum() + 2), 1e-3, 1 - 1e-3)
    up = np.log(a) - np.log(b); dn = np.log(1 - a) - np.log(1 - b); b0 = math.log(pi / (1 - pi)) + float(dn.sum())
    return lambda ps: 1 / (1 + math.exp(-max(-30.0, min(30.0, b0 + sum(float(up[ix[q]] - dn[ix[q]]) for q in ps)))))
class School:
    def __init__(s, d, tokp):
        from kb import KB
        import graph as G
        s.G = G; s.d = d; s.kb = KB(d, tokp); s.c = c = wiki.desk(d); s.nm = G.Names(d)
        s.off = np.fromfile(d + "/links/off.i64", np.int64); s.dst = np.memmap(d + "/links/dst.i32", dtype=np.int32, mode="r")
        s.SH = dict(c.execute("select name, shape from concept")); s.OW = {}; s.kw = {}
        for c_, o in c.execute("select concept, owner from owner"): s.OW.setdefault(c_, []).append(o)
        for x, o, lp in c.execute("select stem, owner, lp from kindword"): s.kw.setdefault(x, {})[o] = lp
        s.prior = dict(c.execute("select owner, lp from kindprior")); s.tst = s.kb.titleindex()[1]; s.whose = {}; s.at = {}; s.pk = 0
        s.trig = {}
        for c_, t in c.execute("select concept, stem from cword"): s.trig.setdefault(t, []).append(c_)
        for m in MARKS: s.trig[m] = list(s.SH)       # a mark may speak for any concept; the tries decide
        # the concepts that the first sentence of an article gives by a typed template, with the year: there the text reads
        # in another setting (the date is not in the words), and the template is a witness that owes nothing to the reading
        s.typed = {k: y for k, y in ((k, wiki.year(v)) for k, v in wiki.templates(c).items()) if y and s.SH.get(k[1]) == "year"}
        s.have = {}
        for a, f in c.execute("select art, concept from know"): s.have.setdefault(a, set()).add(f)
    def linked(s, a): return set(int(x) for x in s.dst[int(s.off[a]):int(s.off[a + 1])])
    def sents(s, a):                                 # the sentences of the first paragraphs: (is it the first sentence, the sentence, its passage)
        p0, np_ = s.c.execute("select p0, np from art where id = ?", (a,)).fetchone(); first = True
        for p in range(p0, p0 + min(np_, NPAR)):
            for x in s.kb.sents(p): yield first, x, p - p0; first = False      # the passage is counted from the first of the text
    def owner(s, a):                                 # a person, a work, a place ...: by the concepts of the card, or by the words of the first sentence
        if a not in s.whose:
            mine = [f for f in s.have.get(a, ()) if f in s.OW]; who = ownerof(mine, s.OW) if mine else None
            if who is None:
                x = next((x for _, x, _ in s.sents(a)), ""); o, pr = guess(set([stem(y) for y in re.findall(r"\w+", x)][:40]) - set(s.tst[a]), s.kw, s.prior); who = o if pr >= SURE else ""
            if len(s.whose) > 2_000_000: s.whose.clear()
            s.whose[a] = who
        return s.whose[a]
    def fires(s, a, concepts, kinds, want=None):     # every place where a cue could give a value of a concept: (concept, cue, side, how far, first, br, link, value, stems)
        own = set(s.tst[a]); lk = None
        for first, x, k in s.sents(a):
            W, ST, SP, BR = cut(x); s.pk = k         # the passage that is read now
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
    def values(s, a, ask, P, kinds, want):           # every value the patterns take in the article a -> {concept: [[value, thing, stems, the patterns that took it]]}
        got = {}; used = set()
        for c_, t, side, far, first, br, link, val, st, b in s.fires(a, ask, kinds, want):
            sh = s.SH[c_]
            for p in P[(c_, t, side)]:
                if p in used or far > p[3] or (p[4] and not first) or (p[5] and not br) or (p[6] and not link): continue
                used.add(p)                          # as in the school: the first place where a pattern works is its answer
                vs = got.setdefault(c_, [])
                for v in vs:                         # the same value again: the same thing, the same number, the same name in another form
                    if (b is not None and b == v[1]) or (sh in ("year", "num") and st == v[2]) or (sh in ("name", "word") and v[1] is None and b is None and samename(val, v[0])): v[3].append(p); break
                else: vs.append([val, b, st, [p]]); s.at[(c_, val, b)] = s.pk     # where the value was read first: the evidence of the claim
        return got
    def decide(s, a, ask, P, kinds, want):           # read the concepts ask of the article a -> {concept: [(belief, value, thing, pattern)]}, the most believed first
        # for a value speak the groups of the patterns that took it, each by its voice; the beliefs of the voices add up as
        # independent witnesses do. What a voice says weighs its belief as a voice in the setting of the sentence: with a typed
        # template of the concept or without (see learn). The pattern told is the strongest voice.
        out = {}
        for c_, vs in s.values(a, ask, P, kinds, want).items():
            res = []; k = 12 if (a, c_) in s.typed else 7      # the belief of a voice in the setting of this sentence
            for v in vs:
                vo = voices(v[3], {q: q[11] for q in v[3]}, {q: q[9] for q in v[3]})
                res.append((vo[0][k] if len(vo) == 1 else B.posterior({0: sum(B.weight(q[k]) for q in vo)}, exclusive=False)[0], v[0], v[1], max(vo, key=lambda q: q[k])))
            out[c_] = sorted(res, key=lambda v: -v[0])
        return out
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
        for p, k in right[0].items():                # believed on the part that taught, and again on the part that did not
            if B.rate(k, fired[0][p]) < PREC or B.rate(right[1][p], fired[1][p]) < PREC: continue
            kept.append(p + (B.rate(right[1][p], fired[1][p]), fired[1][p]))
        # a pattern that a wider one covers with the same or a better rate says nothing new
        def covers(q, p): return q[:3] == p[:3] and q[3] >= p[3] and q[4] <= p[4] and q[5] <= p[5] and q[6] <= p[6] and q != p
        byk = collections.defaultdict(list)
        for p in kept: byk[p[:3]].append(p)
        kept = [p for p in kept if not any(covers(q, p) and q[7] >= p[7] for q in byk[p[:3]])]
        # How much a pattern is believed when it speaks. A pattern was checked alone, but it is used as the voice of the text
        # for a value: of the patterns that took the value, the one believed most alone speaks. There it may be right less
        # often than alone. So every pattern is checked once more where it speaks, on a half of the articles that did not
        # teach. The belief alone is the prior; what the prior is worth against the new checks is found from all the patterns
        # together (kb/belief.py, shrink). The voice is chosen by the belief alone, here and in the reading, so the belief
        # is measured exactly where it is used.
        # The other half checks the mathematics: the value believed most is compared with the card. If the beliefs are
        # honest, of the readings believed at 0.9 nine of ten are right.
        # A voice is worth its checks, and the fifth that did not teach gives a voice five of them (the median). So the cards
        # the school did not take (up to MORE for a concept) are read too: they teach no pattern, they only check the voices.
        # One half of them measures, the other half checks, as above.
        P = collections.defaultdict(list)
        for q in kept: P[q[:3]].append(q)
        want = set(P); part = [[], []]; of = collections.Counter(); seen = set()
        for a in sample:
            if a % 5: continue
            who = s.owner(a); mine = {f for f in s.have.get(a, ()) if who in s.OW.get(f, ())}; h = int(a % 10 == 5)
            for f in mine: of[f] += h
            for f, vs in s.values(a, mine, P, kinds, want).items():
                sh = s.SH[f]; k = key[(a, f)]; kb_ = s.nm.thing(a, k, k, s.linked(a))[0] if sh in ("name", "word") else None
                part[h].append((f, [(same(st, kstems(k, sh), sh) or (sh in ("name", "word") and ((b is not None and b == kb_) or samename(val, k))), [q[:7] for q in ps]) for val, b, st, ps in vs], int((a, f) in s.typed)))
            seen.update((a, f) for f in mine)
        took = set(sample); rnd = random.Random(7); more = 0
        for f in sorted({q[0] for q in kept}):
            rest = [a for a in byc[f] if a not in took]
            for a in rnd.sample(rest, min(MORE, len(rest))):
                if s.owner(a) not in s.OW.get(f, ()): continue
                h = a % 2; of[f] += h; more += 1; seen.add((a, f))
                for f_, vs in s.values(a, {f}, P, kinds, want).items():
                    sh = s.SH[f]; k = key[(a, f)]; kb_ = s.nm.thing(a, k, k, s.linked(a))[0] if sh in ("name", "word") else None
                    part[h].append((f, [(same(st, kstems(k, sh), sh) or (sh in ("name", "word") and ((b is not None and b == kb_) or samename(val, k))), [q[:7] for q in ps]) for val, b, st, ps in vs], int((a, f) in s.typed)))
        # A voice has two settings. Where the first sentence gives the concept by a typed template, the date is not in the
        # words, and what the patterns take there is another thing: so a voice is measured there apart. No card is needed
        # for that: the template itself is the witness. It owes nothing to the reading (kb/graph.py copies: the share is 0),
        # so where the two agree, the reading is right. Every article with such a template is read, with a card or without.
        tcon = {q[0] for q in kept}; nt = 0
        for (a, f), y in sorted(s.typed.items()):
            if f not in tcon or (a, f) in seen or s.owner(a) not in s.OW.get(f, ()): continue
            nt += 1
            for f_, vs in s.values(a, {f}, P, kinds, want).items(): part[a % 2].append((f, [(same(st, [y], "year"), [q[:7] for q in ps]) for val, b, st, ps in vs], 1))
        print(f"  the voices: {more} cards outside the school were read as well, and {nt} sentences with a typed template and no card read here; {len(part[0])} readings measure, {len(part[1])} check; in the setting of a template: {sum(r[2] for r in part[0])} and {sum(r[2] for r in part[1])}  [{time.time()-t0:.0f}s]", flush=True)
        # Which patterns are one witness is learned, not assumed. The votes that measure are split in two: for every tie of
        # TIES the groups are made from the votes alone, the voices are measured on one part and judged on the other (the log
        # score of the judgement against the card), and back. The tie with the best score stays. Tie 0 is one witness for a
        # concept, tie 1 leaves apart all the patterns that do not vote always together.
        alone = {q[:7]: q[7] for q in kept}; votes = collections.defaultdict(list); qsof = collections.defaultdict(list)
        for q in alone: qsof[q[0]].append(q)
        for f, vs, t_ in part[0]:
            for r_, ps in vs: votes[f].append(ps)
        def measure(rows, grp):                      # the belief of every pattern where it speaks, in each setting: (pattern, setting) -> belief
            use = collections.Counter(); ok_ = collections.Counter()
            for f, vs, t_ in rows:
                for r_, ps in vs:
                    for q in voices(ps, grp, alone): use[(q, t_)] += 1; ok_[(q, t_)] += r_
            m = B.shrink([(ok_[k], use[k], alone[k[0]]) for k in use])
            return {(q, t_): B.rate(ok_[(q, t_)], use[(q, t_)], prior=(m * alone[q], m * (1 - alone[q]))) for q in alone for t_ in (0, 1)}, m, use
        def judged(vs, grp, bel, t_): return B.judge([(i, q, bel[(q, t_)], 1) for i, (r_, ps) in enumerate(vs) for q in voices(ps, grp, alone)])
        def score(rows, grp, bel):                   # the log score of the judgements: the card's value, or "none of them"
            t = 0.0
            for f, vs, t_ in rows:
                b_ = judged(vs, grp, bel, t_); hit = [b_[i] for i, (r_, _) in enumerate(vs) if r_]; t -= math.log(max(1e-6, sum(hit) if hit else 1 - sum(b_.values())))
            return t / max(1, len(rows))
        halves = (part[0][0::2], part[0][1::2]); best = None
        print("  which patterns are one witness (the votes of two patterns tied at least so; witnesses in a concept, the median; the log score on the part that did not measure):")
        for tie in TIES:
            grp = {q: (f, g) for f, qs in qsof.items() for q, g in groups(votes[f], qs, tie).items()}
            sc = (score(halves[1], grp, measure(halves[0], grp)[0]) + score(halves[0], grp, measure(halves[1], grp)[0])) / 2
            print(f"    {tie:4.2f}   {int(np.median([len({grp[q] for q in qs}) for qs in qsof.values()])):3d}   {sc:.4f}", flush=True)
            if best is None or sc < best[0]: best = (sc, tie, grp)
        _, tie, grp = best; bel, m, use = measure(part[0], grp); num = {}
        for q in sorted(grp): num.setdefault(grp[q], len(num))
        print(f"  the tie that stays: {tie}; {len(num)} witnesses for {len(qsof)} concepts")
        kept = [q[:7] + (bel[(q[:7], 0)], q[8], q[7], use[(q[:7], 0)] + use[(q[:7], 1)], num[grp[q[:7]]], bel[(q[:7], 1)]) for q in kept]
        # Could the school do without the cards? The same votes, the accuracies learned blind, judged on the part that checks.
        # It is printed, not used: where the patterns of a concept are one witness, nothing tells its accuracy but a key.
        see = {f: blind(votes[f], qs) for f, qs in qsof.items() if votes[f]}; t = [0.0, 0.0]; hp = [0.0, 0.0]; nb = 0
        for f, vs, t_ in part[1]:
            if f not in see: continue
            nb += 1
            for j, b_ in enumerate((judged(vs, grp, bel, t_), B.judge([(i, "body", min(0.999999, max(1e-6, see[f](ps))), 1) for i, (r_, ps) in enumerate(vs)]))):
                hit = [b_[i] for i, (r_, _) in enumerate(vs) if r_]; t[j] -= math.log(max(1e-6, sum(hit) if hit else 1 - sum(b_.values()))); hp[j] += max(b_.values())
        print(f"  the accuracies learned with no card (the patterns taken as independent): the beliefs promise {hp[1]/max(1, nb):.3f}, the log score {t[1]/max(1, nb):.4f}; with the cards: {hp[0]/max(1, nb):.3f}, {t[0]/max(1, nb):.4f}", flush=True)
        c.executescript("drop table if exists pattern; create table pattern(concept text, cue text, side integer, reach integer, first integer, br integer, link integer, prec real, n integer, alone real, spoke integer, grp integer, typed real);"
                        "drop table if exists valkind; create table valkind(concept text, kind text); drop table if exists patuse;")
        c.executemany("insert into pattern values (?,?,?,?,?,?,?,?,?,?,?,?,?)", kept); c.executemany("insert into valkind values (?,?)", [(f, k) for f, ks_ in kinds.items() for k in ks_]); c.commit()
        print(f"  the patterns as voices of the text: {sum(1 for q in kept if q[10])} of {len(kept)} spoke; the belief alone is worth {m:.1f} checks; {sum(1 for q in kept if q[7] < q[9] - 0.05)} are believed less than alone, {sum(1 for q in kept if q[7] < 0.5)} of them less than a half")
        said = collections.Counter(); right_ = collections.Counter(); hope = collections.Counter(); two = collections.Counter(); bins = collections.defaultdict(lambda: [0, 0, 0.0]); ts = [[0, 0, 0.0, 0.0], [0, 0, 0.0, 0.0]]
        for f, vs, t_ in part[1]:
            b_ = judged(vs, grp, bel, t_); i = max(b_, key=b_.get); r_ = vs[i][0]
            x = ts[t_]; x[0] += 1; x[1] += r_; x[2] += b_[i]; b0 = judged(vs, grp, bel, 0); x[3] += b0[max(b0, key=b0.get)]
            said[f] += 1; right_[f] += r_; hope[f] += b_[i]; two[f] += len(vs) > 1
            bn = bins[min(9, int(b_[i] * 10))]; bn[0] += 1; bn[1] += r_; bn[2] += b_[i]
        c.executescript("drop table if exists readcheck; create table readcheck(concept text, said integer, right integer, hoped real, of integer, two integer);")
        c.executemany("insert into readcheck values (?,?,?,?,?,?)", [(f, said[f], right_[f], hope[f], of[f], two[f]) for f in said]); c.commit()
        print("  the check of the whole reading on articles that taught nothing (the value believed most against the card):")
        print("    believed      readings   right           the beliefs promised")
        for i in sorted(bins): n, k, h = bins[i]; print(f"    {i/10:.1f} - {(i+1)/10:.1f}   {n:9d}   {k:5d} = {k/n:.3f}   {h/n:.3f}")
        n = sum(said.values()); print(f"    all         {n:9d}   {sum(right_.values()):5d} = {sum(right_.values())/max(1, n):.3f}   {sum(hope.values())/max(1, n):.3f}")
        for t_, name in ((0, "no typed template"), (1, "a typed template")):
            n, k, h, h0 = ts[t_]; print(f"    the setting, {name}: {n} readings, right {k/max(1, n):.3f}, the beliefs promised {h/max(1, n):.3f}" + (f" (one belief for both settings would promise {h0/max(1, n):.3f})" if t_ else ""))
        print("    concept: right / readings (the beliefs promised); of the cards that have it; the text said two things")
        for f in sorted(said, key=lambda f: -said[f]): print(f"    {f}: {right_[f]}/{said[f]} = {right_[f]/said[f]:.0%} ({hope[f]/said[f]:.0%}); of {of[f]}; {two[f]}")
        cs = collections.Counter(p[0] for p in kept); old = {f for (f,) in c.execute("select distinct concept from rule")}
        print(f"  patterns tried: {len(fired[0])}; kept: {len(kept)} for {len(cs)} concepts ({len(set(cs) - old)} of them had no rule of the first school)  [{time.time()-t0:.0f}s]")
        s.patterns()
    def pats(s):
        P = collections.defaultdict(list)
        for p in s.c.execute("select concept, cue, side, reach, first, br, link, prec, n, alone, spoke, grp, typed from pattern"): P[p[:3]].append(p)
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
    def read(s, out):
        t0 = time.time(); c = s.c; P, kinds = s.pats(); want = set(P); G = s.G; sid = dict(c.execute("select id, sid from art")); fo = open(out, "w", encoding="utf-8")
        if not P: sys.exit("no patterns: run learn first")
        bycon = {p[0] for p in P}; g = sqlite3.connect("file:" + os.path.abspath(s.d) + "/graph.sqlite?mode=ro", uri=True)         # what the other witnesses say is read, never written
        c.executescript("drop table if exists readfact; create table readfact(art integer, concept text, val text, prec real, cue text, side integer, reach integer, first integer, br integer, link integer);")
        rows = []; nsay = 0; nart = 0; stat = collections.Counter(); arts = [a for (a,) in c.execute("select id from art")]
        for n, a in enumerate(arts):
            who = s.owner(a)
            if n % 100000 == 0 and n: print(f"  {n} articles read, {sum(stat.values())} testimonies  [{time.time()-t0:.0f}s]", flush=True)
            if not who: continue
            ask = {f for f in bycon if who in s.OW.get(f, ())}
            if not ask: continue
            s.at = {}; got = s.decide(a, ask, P, kinds, want)
            if not got: continue
            nart += 1; known = collections.defaultdict(list)             # what the other witnesses already call the values of this thing
            for f, o, k in g.execute("select concept, obj, key from say where src = ? and stage != 'read'", (a,)): known[f].append((o, k))
            for c_, vs in got.items():
                sh = s.SH[c_]
                for i, (prec, val, b, p) in enumerate(vs):
                    o = G.obj(b, val)
                    if b is None: o = next((o2 for o2, k in known[c_] if alike(val, k, sh)), o)        # the same value in another writing is the same value, not a rival
                    rows.append((a, c_, val, prec) + p[1:7]); stat[c_] += 1; nsay += 1; t = G.thing(o)
                    fo.write(event(f"{sid[a]}/read/{c_}/{i}", wiki.SOURCE, {"type": "claim", "thing": sid[a], "concept": c_, "value": {"thing": sid[t]} if t is not None else {"text": o}, "key": val, "witness": "text", "way": "read", "p": prec, "stage": "read", "evidence": [{"thing": sid[a], "passage": s.at[(c_, val, b)]}]}, by="teacher/wiki_read.py", ver="2"))
            if len(rows) > 200000: c.executemany("insert into readfact values (?,?,?,?,?,?,?,?,?,?)", rows); rows = []
        c.executemany("insert into readfact values (?,?,?,?,?,?,?,?,?,?)", rows); c.execute("create index readfact_art on readfact(art)"); c.commit()
        print(f"read in {time.time()-t0:.0f}s: {sum(stat.values())} testimonies about {nart} articles of {len(arts)}", flush=True)
        for f, k in stat.most_common(): print(f"  {f}: {k}")
        fo.close(); print(f"{out}: {nsay} claims of the stage read  [{time.time()-t0:.0f}s]")
    def why(s, title):
        for a, t in s.c.execute("select id, title from art where title = ?", (title,)).fetchall():
            print(f"{t}: the owner is «{s.owner(a) or 'not known'}»")
            for f, val in s.c.execute("select concept, val from readfact where art = ? order by concept, prec desc", (a,)): print(f"    {f} -> {val}: read {how(s.c, a, f, val)}")
if __name__ == "__main__":
    d, tokp, cmd = sys.argv[1:4]; sc = School(d, tokp)
    if cmd == "learn": sc.learn(int(sys.argv[4]) if len(sys.argv) > 4 else 3000)
    elif cmd == "read": sc.read(sys.argv[4])
    elif cmd == "patterns": sc.patterns()
    elif cmd == "why": sc.why(sys.argv[4])
