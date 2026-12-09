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
def kstems(k, sh):                                   # the value as it is looked for in the text
    return [k] if sh == "year" else [re.sub(r"\D", "", re.split(r"[.,]", k)[0])] if sh == "num" else stems(k)[:4]
def find(st, k):
    n = len(k)
    return next((i for i in range(len(st) - n + 1) if st[i:i + n] == k), -1)
def chosen(byc, cap, rnd):                           # the things the school reads: at most cap of every concept
    s = set()
    for c_, arts in byc.items(): s.update(rnd.sample(arts, min(cap, len(arts))))
    return sorted(s)
def read(kb, a):                                     # the sentences of the first passages of a thing: (words, their stems)
    p0, np_ = kb.c.execute("select p0, np from art where id = ?", (a,)).fetchone()
    for p in range(p0, p0 + min(np_, NPAR)):
        for x in kb.sents(p): words = WORD.findall(x); yield words, [stem(w) for w in words]
def words(kb, sample, has, SH, tstems):              # -> the words of every concept (the 30 best of each are kept), the 15 best of each to be shown, how often the text tells the value
    tried = dict.fromkeys(SH, 0); said = dict.fromkeys(SH, 0); nsent = dict.fromkeys(SH, 0); near = {c_: {} for c_ in SH}
    for a in sample:
        own = set(tstems[a]); sents = list(read(kb, a))
        for c_, k in has[a].items():
            if not k: continue
            tried[c_] += 1; hit = False
            for ws, st in sents:
                i = find(st, k)
                if i < 0: continue
                hit = True; nsent[c_] += 1; nf = near[c_]
                for x in set(st[max(0, i - 8):i] + st[i + len(k):i + len(k) + 8]) - own - set(k):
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
if __name__ == "__main__":
    from kb import KB
    import graph as G
    d, tokp = sys.argv[1:3]; CAP = next((int(x) for x in sys.argv[3:] if x.isdigit()), 3000); stages = [x for x in sys.argv[3:] if not x.isdigit()]; t0 = time.time()
    if CAP < 1: sys.exit("the things read per concept must be 1 or more: nothing is written")
    kb = KB(d, tokp); c = sqlite3.connect(d + "/kb.sqlite"); g = G.opened(d); r = G.ref(g); SH = dict(c.execute("select name, shape from concept order by rowid"))      # the school writes what it learned into the store: its own connection
    if not r: sys.exit("there is no reference witness: nothing to learn the words from")
    none = [st for st in stages if not g.execute("select 1 from told where stage = ? and right is not null limit 1", (st,)).fetchone()]
    if none: sys.exit(f"no lesson with a key of the stage {', '.join(none)} was poured: nothing is written")      # a stage named wrongly must not empty the table of the question words
    has = {}; byc = {}
    for a, c_, k in g.execute("select src, concept, key from say where who = ? and sign > 0 order by rowid", (r[0],)):
        if c_ in SH and c_ not in has.get(a, ()): has.setdefault(a, {})[c_] = kstems(k, SH[c_]); byc.setdefault(c_, []).append(a)
    sample = chosen(byc, CAP, random.Random(1)); cw, lex, said, tried = words(kb, sample, has, SH, kb.titleindex()[1])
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
