# school.py - what the model learns by itself from the knowledge it was given (kb/pour.py). Nobody tells it the words.
#   the words of a concept - the reference witness says "дата народження = 1856" about a thing; the text of the same
#                            thing says it in words. The words that stand near the value far more often than elsewhere
#                            are the words of the concept ("народився").
#   the shape of a word    - which kind of value the concepts of a word take (a year, a number, a name, a word)
#   the question           - what a question word asks for ("коли" -> a year): from the lessons the teacher gave
# Read: the claims of the reference witness (graph.sqlite, say), the passages, the lessons that were poured (told).
# Written: concept(n, told), cword(concept, stem, w), wshape, qshape.
# Nothing is taken away before there is something to put in its place: with no word of a concept found, or a stage with
# no lessons, the run fails and the tables stay as they were. With no stage named the question words are not learned
# again: the table qshape stays as it was.
# usage: python3 -I kb/school.py data/kb data/tok.json [STAGE of lessons ...] [things per concept, default 3000]
#        python3 -I kb/school.py data/kb data/tok.json [STAGE of lessons ...] cap=3000      with cap= every other word is a stage, also one of digits
# With no cap= the last word, when it is digits, is the number of things; when lessons of a stage of that name were poured too, the run asks for cap=.
#        python3 -I kb/school.py                         checks how a number is looked for in a sentence
import sys, os, re, math, random, time, sqlite3
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import stems, stem, WORD
import mark
YEARRE = re.compile(r"\b1\d{3}\b|\b20\d{2}\b"); SHAPES = ("year", "num", "name", "word"); NPAR = 4
def shape(v):                                        # what a value looks like
    v = v.strip()
    if mark.kind(v) == "number": return "year" if YEARRE.fullmatch(v) else "num"      # a number of the measure (kb/mark.py) is a number with its sign and its fraction: "-12" is no word, "-1999" is no year
    if YEARRE.search(v): return "year"
    if re.match(r"\d", v): return "num"
    return "name" if v[:1].isupper() else "word"
def kstems(k, sh):                                   # the value as it is looked for in the text. The measure (kb/mark.py, kind) says what the key is, here as everywhere:
    if mark.kind(k) == "number" and sh in ("year", "num"): return k.strip()      # a number ("-12.5", "2 505 000", "17 098 246,5"), of a year or of a count: looked for whole (spot), by the measure: the year 1999 is not said by "-1999.5"
    if sh != "num": return stems(k)[:4]              # a name: its first stems, in their order. So a date written out ("9 March 1814"), of a concept of years, is a name: found where the text writes the day, the month and the year so
    v = mark.number(k)                               # a count the measure reads as an answer and not as a key: with a word of size ("603 thousand"). Looked for by its number when that is whole; any other value is not looked for
    return str(v.numerator) if v is not None and v.denominator == 1 else None
def find(st, k):
    n = len(k)
    return next((i for i in range(len(st) - n + 1) if st[i:i + n] == k), -1)
def spot(x, at, st, k):                              # where a sentence (its text, where its words start, their stems) says the value -> (the number of its first word, how many words it takes) or None
    if not isinstance(k, str): i = find(st, k); return (i, len(k)) if i >= 0 else None
    if not mark.within(x, k): return None            # a number: by the measure (kb/mark.py), whole, with its sign and its fraction: "12.8" says no 12 and "-12" says no 12
    C = [m.span() for m in re.finditer(r"\S+", x)]
    for n in range(1, len(C) + 1):                   # the shortest run of written words that says it, and says it still with a neighbour on each side: the "2" of "2 505 000" is no 2
        for j in range(len(C) - n + 1):
            a, b = C[j][0], C[j + n - 1][1]
            if mark.within(x[a:b], k) and mark.within(x[C[max(0, j - 1)][0]:C[min(len(C) - 1, j + n)][1]], k): return sum(p < a for p in at), sum(a <= p < b for p in at)
    return None
def chosen(byc, cap, rnd):                           # the things the school reads: at most cap of every concept -> (all of them, {concept: its own things})
    own = {c_: set(rnd.sample(arts, min(cap, len(arts)))) for c_, arts in byc.items()}      # a concept is tried on its own things alone: a thing drawn for another concept is read, and not for this one
    return sorted(set().union(*own.values())), own
def read(kb, a):                                     # the sentences of the first passages of a thing: (the sentence, where its words start, their stems)
    p0, np_ = kb.c.execute("select p0, np from art where id = ?", (a,)).fetchone()
    for p in range(p0, p0 + min(np_, NPAR)):
        for x in kb.sents(p): ws = list(WORD.finditer(x)); yield x, [m.start() for m in ws], [stem(m.group()) for m in ws]
def words(kb, sample, has, SH, tstems, mine):         # -> the words of every concept (the 30 best of each are kept), the 15 best of each to be shown, how often the text tells the value
    tried = dict.fromkeys(SH, 0); said = dict.fromkeys(SH, 0); nsent = dict.fromkeys(SH, 0); near = {c_: {} for c_ in SH}
    for a in sample:
        own = set(tstems[a]); sents = list(read(kb, a))
        for c_, k in has[a].items():
            if not k or a not in mine[c_]: continue      # mine: {concept: the things drawn for it}
            tried[c_] += 1; hit = False
            for snt, at, st in sents:
                w = spot(snt, at, st, k)
                if not w: continue
                i, n = w; hit = True; nsent[c_] += 1; nf = near[c_]
                for x in set(st[max(0, i - 8):i] + st[i + n:i + n + 8]) - own - set(() if isinstance(k, str) else k):
                    if len(x) > 1 and not x[0].isdigit(): nf[x] = nf.get(x, 0) + 1
            said[c_] += hit
    cw = []; lex = {}
    for c_ in SH:
        ws = []
        for x, k in near[c_].items():
            if k < 5 or k < 0.03 * nsent[c_]: continue
            df = kb.df(x)
            if df <= 0: continue
            pmi = math.log((k / nsent[c_]) / (df / kb.np))
            if pmi > 1.0: ws.append((pmi * math.sqrt(k / nsent[c_]), x))
        top = sorted(ws, reverse=True)[:30]; cw += [(c_, x, w) for w, x in top]; lex[c_] = [x for w, x in top[:15]]
    return cw, lex, said, tried
def asked(a):                                        # the words after the tokenizer -> (the stages, each once; the things per concept or None; was that number told by its place) or None: said wrongly
    caps = [x[4:] for x in a if x.startswith("cap=")]; rest = [x for x in a if not x.startswith("cap=")]; num = lambda x: x.isascii() and x.isdigit()
    if len(caps) > 1 or not all(num(x) for x in caps) or "" in rest: return None
    last = not caps and bool(rest) and num(rest[-1]); cap = int(caps[0]) if caps else int(rest[-1]) if last else None
    return list(dict.fromkeys(rest[:-1] if last else rest)), cap, last
def check():
    S = lambda x, k: spot(x, [m.start() for m in WORD.finditer(x)], [stem(w) for w in WORD.findall(x)], kstems(k, "num"))
    assert S("It was 12.8 degrees there.", "-12.5") is None and S("It was 12.8 degrees there.", "12") is None and S("It was -12 there.", "12") is None      # a number is compared whole: not by the digits before its point, not without its sign
    assert S("It was -12,5 degrees there.", "-12.5") == (2, 2) and S("It was 12.8 and then 12 degrees.", "12") == (6, 1) and S("About 2 505 000 people and 2 dogs.", "2") == (6, 1) and S("About 2 505 000 people.", "2505000") == (1, 3)
    assert kstems("12 or 13", "num") is None and kstems("839 1", "num") is None and kstems(" 17 098 246", "num") == "17 098 246" and S("An area of 17 098 246 there.", "17 098 246") == (3, 3) and S("An area of 17098246 there.", "17 098 246") == (3, 1) and kstems("1856", "year") == "1856" and spot("Born in 1856 there.", [0, 5, 8, 13], ["born", "in", "1856", "there"], ["1856"]) == (2, 1)      # a year that is a number goes the way of a number; stems are found as before
    Y = lambda x, k: spot(x, [m.start() for m in WORD.finditer(x)], [stem(w) for w in WORD.findall(x)], kstems(k, "year"))
    assert S("It has 1 234 567 890 123 parts.", "1234567890123") == (2, 5) and S("In 1 234 567 890 123 parts and 7 more.", "7") == (8, 1)      # a number of any length written with spaces is found whole
    assert Y("It was -1999.5 there.", "1999") is None and Y("Born in 1999 there.", "1999") == (2, 1) and Y("From 1998 to 1999.", " 1999") == (3, 1) and kstems("2 505 000", "year") == "2 505 000"      # a year is a number of the measure: not the digits of another number
    assert kstems("17 098 246,5", "num") == "17 098 246,5" and S("An area of 17 098 246,5 there.", "17 098 246,5") == (3, 4) and S("An area of 17 098 246 there.", "17 098 246,5") is None and kstems("603 тис", "num") == "603000"      # a count with a fraction, written as thousands, is the number the measure reads
    D = kstems("9 March 1814", "year"); assert D == stems("9 March 1814") and len(D) == 3 and spot("Born on 9 March 1814 there.", None, [stem(w) for w in WORD.findall("Born on 9 March 1814 there.")], D) == (2, 3) and spot("Born in 1814 there.", None, ["born", "in", "1814", "there"], D) is None      # a date written out is a name: its words, in order
    import sqlite3
    class K:                                         # a store of two things, a sentence each
        np = 10; c = sqlite3.connect(":memory:"); c.execute("create table art(id, p0, np)"); c.executemany("insert into art values (?, 0, 1)", [(1,), (2,)])
        def sents(s, p): return ["x y"]
        def df(s, x): return 1
    byc = {"c": [1, 2], "d": [1], "e": [2]}; has = {1: {"c": ["x"], "d": ["x"]}, 2: {"c": ["x"], "e": ["x"]}}; sample, own = chosen(byc, 1, random.Random(1))
    assert sample == [1, 2] and all(len(v) == 1 for v in own.values()) and words(K(), sample, has, dict.fromkeys("cde", "name"), {1: [], 2: []}, own)[3] == {"c": 1, "d": 1, "e": 1}      # cap=1: the two other concepts bring both things in, and the concept of both is still tried on one
    assert asked(["a", "b", "a"]) == (["a", "b"], None, False) and asked(["a", "123"]) == (["a"], 123, True) and asked(["123", "a", "cap=5", "123"]) == (["123", "a"], 5, False) and asked([]) == ([], None, False)      # a stage named twice is one; with cap= a word of digits is a stage
    assert asked(["a", "cap=5", "cap=6"]) is None and asked(["cap=x"]) is None and asked(["cap="]) is None and asked(["12", "34"]) == (["12"], 34, True)
    print("school: a number is found whole")
if __name__ == "__main__":
    if len(sys.argv) < 2: check(); sys.exit()
    A = asked(sys.argv[3:]) if len(sys.argv) > 2 else None
    if not A: sys.exit("usage: school.py data/kb data/tok.json [STAGE of lessons ...] [things per concept, default 3000 | cap=3000]     no argument: the search of a number is checked")
    from kb import KB
    import graph as G
    d, tokp = sys.argv[1:3]; stages, CAP, last = A; CAP = 3000 if CAP is None else CAP; t0 = time.time()
    if CAP < 1: sys.exit("the things read per concept must be 1 or more: nothing is written")
    kb = KB(d, tokp); c = sqlite3.connect(d + "/kb.sqlite"); g = G.opened(d); r = G.ref(g); SH = dict(c.execute("select name, shape from concept order by rowid"))      # the school writes what it learned into the store: its own connection
    if not r: sys.exit("there is no reference witness: nothing to learn the words from")
    if last and g.execute("select 1 from told where stage = ? limit 1", (sys.argv[-1],)).fetchone(): sys.exit(f"{sys.argv[-1]} is the last word and lessons of a stage of that name were poured: say the things per concept as cap=N, then every other word is a stage. Nothing is written")
    none = [st for st in stages if not g.execute("select 1 from told where stage = ? and right is not null limit 1", (st,)).fetchone()]
    if none: sys.exit(f"no lesson with a key of the stage {', '.join(none)} was poured: nothing is written")      # a stage named wrongly must not empty the table of the question words
    has = {}; byc = {}
    for a, c_, k in g.execute("select src, concept, key from say where who = ? and sign > 0 order by rowid", (r[0],)):
        if c_ in SH and c_ not in has.get(a, ()): has.setdefault(a, {})[c_] = kstems(k, SH[c_]); byc.setdefault(c_, []).append(a)
    sample, own = chosen(byc, CAP, random.Random(1)); cw, lex, said, tried = words(kb, sample, has, SH, kb.titleindex()[1], own)
    print(f"words: read {len(sample)} things, {len(cw)} words of concepts [{time.time()-t0:.0f} s]", flush=True)
    if not cw: sys.exit("no word of a concept was found: nothing to learn, the tables of the school are left as they were")
    ws = {}
    for c_, x, w in cw:
        v = ws.setdefault(x, [0.0] * 5); v[4] += w; v[SHAPES.index(SH[c_])] += w
    qs = {}
    for st in stages:                                # what the words of a question ask for
        for q, key in g.execute("select q, right from told where stage = ? and right is not null order by rowid", (st,)):
            w = next(iter(WORD.findall(q.lower())), None); way = key.split("|")[0]; sh = "num" if mark.kind(way) == "range" else shape(way)
            if w is not None: qs.setdefault(w, {}); qs[w][sh] = qs[w].get(sh, 0) + 1      # a question of signs alone ("?") has no word that asks
    if stages and not qs: sys.exit(f"no question of the stages {', '.join(stages)} has a word: there is no question word to learn, the tables of the school are left as they were")
    c.execute("begin")                               # the old tables go and the new ones come in one transaction: a run that stops in the middle leaves the store as it was
    for x in ("drop table if exists cword", "drop table if exists wshape", "create table cword(concept text, stem text, w real)", "create table wshape(stem text primary key, year real, num real, name_ real, word real)") + \
             (("drop table if exists qshape",) if stages else ()) + ("create table if not exists qshape(word text, shape text, p real)",): c.execute(x)      # no stage was named: the question words that were learned stay
    c.executemany("update concept set n = ?, told = ? where name = ?", [(len(byc.get(c_, ())), said[c_] / max(1, tried[c_]), c_) for c_ in SH])
    c.executemany("insert into cword values (?,?,?)", cw)
    c.executemany("insert into wshape values (?,?,?,?,?)", [(x, v[0] / v[4], v[1] / v[4], v[2] / v[4], v[3] / v[4]) for x, v in ws.items() if v[4] > 0])
    for w, dct in qs.items():
        tot = sum(dct.values()) + 2.0
        c.executemany("insert into qshape values (?,?,?)", [(w, sh, (dct.get(sh, 0) + 0.5) / tot) for sh in SHAPES])
    c.commit()
    print("concept: claims of the reference; told in the text; its words")
    for c_ in SH: print(f"  {c_} ({SH[c_]}): {len(byc.get(c_, ()))}; {said[c_]}/{tried[c_]}; {', '.join(lex[c_][:8])}")
    print((f"question words: {len(qs)} from the lessons of {', '.join(stages)}" if stages else "question words: no stage was named, the table is left as it was") + f"; done in {time.time()-t0:.0f} s")
