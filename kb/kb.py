# kb.py - the knowledge store at work: search it, answer a question from it.
# The store holds what was poured into it as events of the template (kb/typed.py, kb/pour.py) and nothing else: the
# things, their texts, their names and links, the bonds of the graph. This file only knows how to look things up.
#   the graph   a name of the question -> a thing; a word of the question -> a concept; the bond of the thing is the answer
#   the reader  the passages found by the words and by the meaning of the question are read; every word that could be
#               the answer collects votes from the sentences that hold the words of the question. Which word may be
#               a year, a number or a name the reader does not decide: the teacher wrote the sort of every word
#               (kb/typed.py, the sorts of a text), and the store keeps it by the word (sort.u8)
import os, re, math, sqlite3, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import Tok, stems, stem, WORD, language, tokenizer
import disk
import kernels
import turn
from typed import SORTS, IS
from common import L
from near import Near
QSTOP = set(stems(L.STOP))                           # the words of a question that name nothing to look for: the language says them (lang/)
NO, COMMON, NAME, PLACE, PATR, YEAR, NUM = (SORTS.index(x) + 1 for x in "-wNPFyn")     # the sorts of a word, as the store keeps them
NAMES = (NAME, PLACE, PATR); FITS = {"year": (YEAR,), "num": (YEAR, NUM), "name": (NAME, PLACE), "place": (PLACE,), "any": (COMMON, NAME, PLACE, PATR)}   # the sorts that answer a question of a kind
ASKS = {"entity": "name", "place": "place", "time": "year", "number": "num"}      # what a form of the language asks for (kb/typed.py, a form) -> the kind of the question
OFTEN = 5                                              # a shared link of experience (a word, a question word) is full after so many different questions
def spread_on():                                       # association (kb/spread.py) is a part of the living graph: LIVE=1 turns it on, SPREAD=0 turns it off
    v = os.environ.get("SPREAD"); return v != "0" and bool(v or os.environ.get("LIVE"))
def liked(F, mu, sd, w):                               # the learned reader on the signs of the candidates -> (the probability of each, their numbers from the most liked on)
    z = ((F - mu) / sd) @ w; pr = np.exp(z - z.max()); pr /= pr.sum(); return pr, np.argsort(-pr)      # of candidates liked alike the first of this order answers: the trainer judges by the same call (kb/reader_train.py)

def _title_match(shared, other):
    """Same policy for a single title and a batch of packed sets."""
    return (other == 0) | ((shared >= 2) & (other <= 1))


def _title_ids(index, titles, term, terms):
    # Only disk.make_titles guarantees distinct NUL-separated stems.
    limit = 200000
    if type(index) is disk.Post and type(titles) is disk.Stems and all(type(x) is str for x in terms):
        rows = index.rows(term)
        if rows is None:
            return ()
        rows = rows[:limit]
        keys = {x.encode("utf-8") for x in terms}
        counts = kernels.overlaps(rows, titles.off, titles.has, titles.b, keys)
        if counts is not None:
            return rows[_title_match(*counts.T)].tolist()
    return index.get(term, ())[:limit]


class KB:
    def __init__(s, d, tokp):
        language(d); tokenizer(d, tokp); s.d = d; s.c = disk.ro(d + "/kb.sqlite")     # the store is read, not written: one connection to each of its books, a small cache of its own, the files mapped (kb/disk.py)
        s.w = disk.world(d); s.t = disk.ro(s.w)      # the things and the search of words: from the store of the world (kb/world.py)
        s.t.execute("create virtual table if not exists temp.fv using fts5vocab(main, f, row)")
        s.tok = disk.mm(d + "/tok.u16", np.uint16); s.P = disk.mm(d + "/pass.u32", np.uint32).reshape(-1, 2)
        s.np = len(s.P); s.tk = Tok(tokp); s._df = {}; f = d + "/sort.u8"
        if not os.path.exists(f) or os.path.getsize(f) != len(s.tok): sys.exit(f"{d}: the texts of this store have no sorts of words (kb/typed.py): pour it again")
        s.S = disk.mm(f, np.uint8) if len(s.tok) else np.zeros(0, np.uint8)
    def close(s):
        # SQLite readers are thread-bound. Release even the lazily opened ones
        # while the worker that owns them is still alive.
        for attr in ("c", "t", "_names", "_tc", "_gr"):
            db = getattr(s, attr, None)
            if db is not None: db.close()
        if getattr(s, "_vec", None) is not None: s._vec.id.c.close()
    def df(s, t):
        if t not in s._df:
            if len(s._df) >= 50_000: s._df.clear()   # what was asked of the store is kept to be asked once; not without end
            r = s.t.execute("select doc from temp.fv where term = ?", (t,)).fetchone(); s._df[t] = r[0] if r else 0
        return s._df[t]
    def idf(s, t): d = s.df(t); return math.log(1 + (s.np - d + 0.5) / (d + 0.5))
    def toks(s, p): a = int(s.P[p, 0]); b = int(s.P[p + 1, 0]) if p + 1 < s.np else len(s.tok); return s.tok[a:b]
    def sents(s, p): return [x for x in s.tk.decode(s.toks(p)).split("\n") if x]
    def read(s, p):                                     # the sentences of a passage -> (the sentence, its words, the sort of every word as the teacher gave it)
        a = int(s.P[p, 0]); b = int(s.P[p + 1, 0]) if p + 1 < s.np else len(s.tok); t = s.tok[a:b]; m = s.S[a:b]; out = []; i = 0
        for j in np.flatnonzero(t == 1):
            snt = s.tk.decode(t[i:j]); ws = WORD.findall(snt); so = m[i:j]; so = bytes(so[so != 0]); i = int(j) + 1
            if ws: out.append((snt, ws, so if len(so) == len(ws) else bytes([NO]) * len(ws)))
        return out
    def forms(s, q):                                    # the forms of the language in a question, as the teacher marked them -> [(the word, [(use, target, genders, numbers)])]
        if not hasattr(s, "_forms"):
            s._forms = {}
            try:
                for f, use, target, g, n in s.t.execute("select surface, use, target, gender, number from form"): s._forms.setdefault(f, []).append((use, target, g, n))
            except sqlite3.OperationalError: pass
        return [(w, s._forms[w]) for w in WORD.findall(q.lower()) if w in s._forms] if s._forms else []
    def referent(s, a):                                 # what a thing is and how it is pointed at, as the teacher said -> (kinds, genders, numbers), or None
        try: r = s.t.execute("select kinds, gender, number from referent where art = ?", (a,)).fetchone()
        except sqlite3.OperationalError: r = None
        return r
    def title(s, p): return s.t.execute("select title from art where id = ?", (int(s.P[p, 1]),)).fetchone()[0]
    def name(s, a): return s.t.execute("select title from art where id = ?", (a,)).fetchone()[0]       # the title of a thing: it tells the thing from its namesakes
    def label(s, a): return s.t.execute("select label from art where id = ?", (a,)).fetchone()[0]      # how a thing is said in an answer
    def qterms(s, q):
        ts = [t for t in dict.fromkeys(stems(q)) if t not in QSTOP]
        keep = [t for t in ts if 0 < s.df(t) < 0.03 * s.np]              # a word in more than 3% of passages finds nothing
        return keep or [t for t in ts if s.df(t) > 0]
    def search(s, terms, n=40, col=None, require=()):
        q = " OR ".join(f'"{t}"' for t in terms)
        if require: q = " AND ".join(f'"{t}"' for t in require) + (f" AND ({q})" if terms else "")
        elif not terms: return []
        if col: q = f"{col} : ({q})"
        # An unavailable search is not evidence of an empty result. A second
        # attempt within this turn must still reach SQLite.
        try: return s._search(q, n)
        except sqlite3.OperationalError: return []
    @turn.reuse(connection=lambda s: s.t)
    def _search(s, q, n):
        return [(r[0] - 1, -r[1]) for r in s.t.execute("select rowid, bm25(f, 4.0, 1.0) from f where f match ? order by 2 limit ?", (q, n))]
    def count(s, terms, limit=50):                                      # passages that hold all the terms
        q = " AND ".join(f'"{t}"' for t in terms)
        return s._count(q, limit)
    @turn.reuse(connection=lambda s: s.t)
    def _count(s, q, limit):
        return [r[0] - 1 for r in s.t.execute("select rowid from f where f match ? limit ?", (q, limit))]
    def titleindex(s):                                  # (stem of a title word -> the articles whose title has it, article -> the stems of its title, article -> its passages): tables on the disk, read in place (kb/disk.py)
        if not hasattr(s, "_ti"): s._tc, *t = disk.titles(s.d); s._ti = tuple(t)
        return s._ti
    def title_candidates(s, terms, *, ordered=True):
        """Return the shortlist and coverage without changing the current question.

        Ordered queries break frequency ties by first mention. The ordinary
        reader keeps its existing set traversal and floating-point sums.
        """
        got, coverage = s.title_scores(terms, ordered=ordered)
        return sorted(got, key=lambda a: -got[a])[:8], coverage
    def title_scores(s, terms, *, ordered=True):
        """Preserve equal evidence independently of the index traversal order."""
        idx, tst, npass = s.titleindex()
        if ordered:
            terms = tuple(dict.fromkeys(terms))
        T = set(terms)
        total = math.fsum if ordered else sum
        tot = total(s.idf(t) for t in T) or 1
        got, coverage = {}, {}
        for t in sorted(terms if ordered else T, key=idx.n)[:3]:
            for a in _title_ids(idx, tst, t, T):
                if a in got: continue
                ts = set(tst[a]); hit = ts & T
                if _title_match(len(hit), len(ts) - len(hit)):
                    weight = total(s.idf(x) for x in hit)
                    got[a] = weight - 2.0 * (len(ts) - len(hit)) + 0.8 * math.log(1 + npass[a])
                    coverage[a] = weight / tot
        return got, coverage
    @turn.reuse(lambda pair: (pair[0].copy(), pair[1].copy()), connection=lambda s: s.t)
    def _focus(s, terms):
        return s.title_candidates(terms, ordered=False)
    def focus(s, terms):
        s._wide, s._cov = s._focus(tuple(terms))
        return s._wide[:3]
    def thing(s, fa, rk, pr, tstems):                   # the answer is a thing, not a word: the words the reader likes are names of the things the subject links to
        A = getattr(s, "_as", None) if getattr(s, "_aq", None) is not None and spread_on() else None; lit = {a: v for a, v, _ in A["things"]} if A else {}
        if (not fa and not lit) or pr is None: return None
        if not hasattr(s, "_g"):
            f = s.d + "/links/off.i64"; s._g = (disk.mm(f, np.int64), disk.mm(s.d + "/links/dst.i32", np.int32)) if os.path.exists(f) else None
        if s._g is None: return None
        off, dst = s._g; w = {k: float(pr[i]) for i, k in enumerate(rk)}; w = dict(sorted(w.items(), key=lambda x: -x[1])[:10]); top = rk[0]; sc = {}
        near = {int(x) for f in fa for x in dst[int(off[f]):int(off[f + 1])]} | set(lit)                 # the things the subject links to, and the things the question brings to mind
        for x in near:
            ts = set(tstems.get(x, ())); m = [t for t in ts if t in w]
            if m and x not in fa: sc[x] = (sum(w[t] for t in m) * len(m) / len(ts), top in m, lit.get(x, -1e9))      # the votes of all its names, by the share of the name they make
        if not sc: return None
        o = sorted(sc, key=lambda x: (-sc[x][0], -sc[x][2]))
        if not sc[o[0]][1] or (len(o) > 1 and sc[o[1]][0] >= sc[o[0]][0] * 0.999 and sc[o[1]][2] >= sc[o[0]][2]): return None     # the reader's own first word must be one of its names; of equal things the more associated one; a full tie is no answer
        return s.label(o[0])
    def assoc(s, q):                                    # association (kb/spread.py): the senses of the names in context, the things where the lights meet
        if not spread_on(): return None
        if getattr(s, "_aq", None) != q:
            if not hasattr(s, "_sp"):
                from spread import Spread
                s._sp = Spread(s)
            s._aq = q; s._as = s._sp.think(q, top=300)
        return s._as
    def names(s):                                       # the book of names: one connection for all who read it (the association, the names of a question, a talk)
        if not hasattr(s, "_names"): s._names = disk.ro(s.w, 2048)
        return s._names
    def graph(s):
        if not hasattr(s, "_gr"):
            f = s.d + "/graph.sqlite"; s._gr = disk.ro(f, 2048) if os.path.exists(f) else None
        return s._gr
    def counts(s):
        """Count once per open version, only if the reader asks for the inventory."""
        graph = s.graph()
        key = tuple(db.execute("pragma data_version").fetchone()[0] for db in (s.c, graph) if db is not None)
        if getattr(s, "_count_version", None) != key:
            objects, = s.c.execute("select count(*) from art").fetchone()
            links, facts = ((None, None) if graph is None else
                            graph.execute("select count(*), coalesce(sum(fact),0) from edge").fetchone())
            s._inventory = objects, links, facts
            s._count_version = key
        return s._inventory
    def felt(s):                                        # experience (kb/exp.py): how the shared links of an answer were judged
        # Two kinds of links, both shared by many questions:
        #   word - a word of the question -> a concept. Every different question that agreed moves the link up by a fifth, every one
        #          that disagreed moves it down. The same question told again adds nothing: it is one case.
        #   ask  - the first word of the question -> the shape of the answer: in how many different questions that shape was right.
        # A word link is lent to the neighbours of its word (kb/near.py): "зняв" -> режисер speaks, more quietly, for "режисував" too.
        # -> {"word": {(word, concept): from -1 to +1}, "ask": {(first word, shape): count},
        #     "lent": {(word, concept): (strength lent by neighbours, [(neighbour, how near, its strength)])}, "all": word and lent added,
        #     "shape": {word: {shape: share}} - a link to a concept says what shape the answer has: the school knows it for "впадає"
        #              from the text; "тече" learns it from the link it was lent}
        if getattr(s, "_felt", None) is None:
            s._felt = {"word": {}, "ask": {}, "lent": {}, "all": {}, "shape": {}}; g = s.graph()
            # Two switches, apart. EXP=0 leaves out these links and the reader of experience (reader, below); the lines of the witness "experience" stay in the bonds.
            # A stage turned off in the graph (kb/graph.py off) takes its lines out of the bonds; its lines of feel are still read here, and the reader stays. With no experience at all: both.
            if g is not None and os.environ.get("EXP") != "0":
                try: rows = g.execute("select kind, a, b, sum(v) from (select kind, a, b, q, case when sum(sign) > 0 then 1 when sum(sign) < 0 then -1 else 0 end v from feel group by kind, a, b, q) group by kind, a, b").fetchall()
                except sqlite3.OperationalError: rows = []
                for kind, a_, b_, net in rows:
                    if kind == "word": s._felt["word"][(a_, b_)] = max(-OFTEN, min(OFTEN, net)) / OFTEN       # 0: judged both ways, it does not hold
                    elif kind == "ask" and net > 0: s._felt["ask"][(a_, b_)] = net
                sch = s.school(); W = s._felt["word"]; near = Near(s.d); enabled = near.on()
                try: L = s._felt["lent"] = near.spread(W, sch[1] if sch else None)
                finally:
                    if enabled: near.c.close()
                A = s._felt["all"] = {k: max(-1.0, min(1.0, W.get(k, 0.0) + (L[k][0] if k in L else 0.0))) for k in set(W) | set(L)}
                if sch and enabled:
                    for (t, f), v in A.items():
                        if v > 0 and f in sch[1]: h = s._felt["shape"].setdefault(t, dict.fromkeys(("year", "num", "name", "word"), 0.0)); h[sch[1][f]] += v
                    for h in s._felt["shape"].values():
                        n = sum(h.values())
                        for k in h: h[k] /= n
        return s._felt
    def byname(s, q):                                   # the book of names: which thing people mean by the name that stands in the question
        s.names()
        s._one = False; s._cands = None; s._name = None; s._named = None       # _name: the name read from the question, the things that carry it, those of them that stay (kb/exam.py looks at it)
        ws = [w for w in re.findall(r"[\w'’-]+", q)]; best = None; near = {}; A = s.assoc(q)
        for n in range(min(4, len(ws)), 0, -1):                                    # a name written as a name: a capital letter past the first word; the longest wins
            for i in range(len(ws) - n + 1):
                if not any(w[:1].isupper() for j, w in enumerate(ws[i:i + n]) if i + j > 0): continue
                rows = s._names.execute("select art, n from name where name = ? order by art", (" ".join(ws[i:i + n]).lower(),)).fetchall(); tot = sum(r[1] for r in rows)
                if tot >= 5 and (best is None or tot > best[0]): best = (tot, rows); span = " ".join(ws[i:i + n]); at = set(range(i, i + n))
            if best: break
        if A and A["senses"]:                          # association (kb/spread.py)
            if best:                                   # the senses of that name in the context of the other names of the question
                for sp_, _, ss in A["senses"]:
                    if sp_ == span.lower(): near = {a: v for v, a, _ in ss}
        if not best: return s._wide[:3]
        # The layer of context: of the things that carry the name, the one that the other words of the question point at.
        # A thing with a namesake has the bonds "це" (kb/graph.py): the words of its own definition and title, each with its witnesses.
        tot, rows = best; every = rows; rows = [(a, k) for a, k in rows if k / tot >= 0.05]; lit = {}; g = s.graph(); s._name = (span, every, rows)
        if g is not None and len(rows) > 1:
            ctx = set(stems(q)) - set(stems(span))
            for a, k in rows: lit[a] = sum(n for key, n in g.execute("select key, n from edge where src = ? and concept = ?", (a, IS)) if key in ctx)
        # where its own words do not tell the things apart, the links to the other names of the question do (near, from the association)
        named = [a for a, k in sorted(rows, key=lambda r: (-lit.get(r[0], 0), -near.get(r[0], 0.0), -r[1]))][:3]; s._named = named[0] if named else None
        v = sorted(lit.values(), reverse=True); s._one = len(rows) == 1 or (len(v) > 1 and v[0] > v[1])     # the name has one thing, or the context chose it: a bond of a namesake is then an answer about another thing
        if A and A["senses"]:
            # A question may name several things ("Шевченко, який грав за «Мілан»"). Each name gets its sense in the context of the
            # others (the association); which of the things is the subject is decided by the bond that is asked: the club has no date of birth.
            # Another thing of the question is read by the same rule as the subject: a stretch written as a name, the longest wins,
            # and it shares no word with a name already read ("Михайло" inside "Михайло Коцюбинський" is not another man).
            mine = {a for a, k in rows}; first = named[:1] if s._one else named; taken = set(at); other = []; share = {}; lit1 = None
            if s._one and len(rows) > 1 and s._sp:
                x, w = s._sp.step(first[0]); lit1 = {}
                for a_, w_ in zip(x.tolist(), w.tolist()): lit1[a_] = lit1.get(a_, 0.0) + w_
            for (i, m, sp_, kk, _), (_, _, ss) in sorted(zip(A["sources"], A["senses"]), key=lambda x: (-x[0][1], -x[0][3])):
                here = set(range(i, i + m))
                if not ss or here & taken or not any(ws[j][:1].isupper() for j in here if j > 0): continue
                taken |= here
                # every sense of the name comes, with its share in the context: of them the asked bond takes the likeliest that has it
                # ("народився Вашингтон": the city is the likeliest sense, but a city has no date of birth)
                # The two layers agree: when the words of the question have chosen the sense of the subject ("роману «Петро Перший»" is
                # the novel, not the tsar), the senses of the other names are judged again by the light of that very thing.
                if lit1 is not None:
                    # a rare sense of the name comes too when the subject itself leads to it (the novel links to its author)
                    all_ = s._sp.meant(" ".join(stem(w) for w in sp_.split())); tot_ = sum(n_ for _, n_ in all_) or 1.0; have_ = {a for _, a, _ in ss}
                    ss = list(ss) + [(n_ / tot_, a, n_ / tot_) for a, n_ in all_ if a in lit1 and a not in have_]
                    z = sum(v * (1.0 + lit1.get(a, 0.0)) for v, a, _ in ss) or 1.0; ss = sorted(((v * (1.0 + lit1.get(a, 0.0)) / z, a, p_) for v, a, p_ in ss), reverse=True)
                for v, a, _ in ss:
                    if a not in mine and a not in share: share[a] = v; other.append(a)
            s._cands = list(dict.fromkeys(first + other))[:3 + 16]; s._nfirst = len(first); s._share = share
        for a in named: s._cov.setdefault(a, 1.0)
        s._wide = named + [a for a in s._wide if a not in named]; return s._wide[:3]
    # The reader. It does not pick a sentence, it picks a fact: every word that could be the answer collects votes from
    # the sentences that hold the words of the question; one article gives one vote; the closer to those words, the stronger.
    # The same count is the check: an answer that few independent articles agree on is given as "not sure".
    def kind2(s, q):
        k = L.ask_kind(q)                               # by its words: the language says it (lang/)
        if k: return k
        for _, rd in s.forms(q):                        # the forms the teacher marked say it wherever they stand: "А де він помер?"
            for use, target, _, _ in rd:
                if use == "ask": return ASKS[target]
        return "any"
    def vec(s):                                         # the vectors (kb/vec.py), when they are built
        if not hasattr(s, "_vec"):
            d = os.path.dirname(s.c.execute("pragma database_list").fetchone()[2]); s._vec = None
            if os.path.exists(d + "/pvc.i8") and not os.environ.get("NOVEC"):
                from vec import Vec; s._vec = Vec(d)
        return s._vec
    def qvec(s, q):                                     # the question as a place among the passages: its words without the question words
        V = s.vec(); ws = [w for w in WORD.findall(q) if stem(w) not in QSTOP]
        return V.place(V.text(ws)) if ws else None
    def qtype(s, q):                                    # "Яка найдовша річка ..." asks for a river: the noun after the question word
        return L.ask_class(q)
    def reader(s):
        if not hasattr(s, "_rd"):
            f = os.path.join(os.path.dirname(s.c.execute("pragma database_list").fetchone()[2]), "reader.npz")
            fx = f[:-4] + "-exp.npz"                    # the reader fitted again on everything the model was told (kb/exp.py refit); a part of the living graph, off with EXP=0
            if os.environ.get("LIVE") and os.environ.get("EXP") != "0" and os.path.exists(fx): f = fx
            if os.path.exists(f) and not os.environ.get("NOREADER"): import choose; s._rd = dict(np.load(choose.whole(f), allow_pickle=True))      # not read while its fit is putting it in place, or was stopped there
            else: s._rd = None
            if s._rd: s._rd["w"] = s._rd["w"].item(); s._rd["sure"] = float(s._rd["sure"])
        return s._rd
    # What the store learned at school (kb/school.py): the words that the text uses near every concept, and what a question
    # word asks for. With it the concept is found without a rule: "написав" points to "автор" because the texts say so.
    def concept_types(s):
        # The schema is declared by events, even in a store without text lessons.
        if not hasattr(s, "_concept_types"):
            s._concept_types = dict(s.c.execute("select name, shape from concept"))
        return s._concept_types
    def school(s):
        if not hasattr(s, "_sch"):
            s._sch = None
            try:
                cw = {}
                for f, x, w in s.c.execute("select concept, stem, w from cword"): cw.setdefault(f, {})[x] = w
                top = {}
                for d_ in cw.values():                      # a word belongs to the concept it stands near most; to the others by their share of that
                    for x, w in d_.items(): top[x] = max(top.get(x, 0.0), w)
                for d_ in cw.values():
                    for x in d_: d_[x] /= top[x]
                sh = s.concept_types(); qs = {}
                for w, k, pr in s.c.execute("select word, shape, p from qshape"): qs.setdefault(w, {})[k] = pr
                wsh = {x: dict(zip(("year", "num", "name", "word"), v)) for x, *v in s.c.execute("select stem, year, num, name_, word from wshape")}
                s._sch = (cw, sh, qs, wsh, {f: set(stems(f)) for f in sh})
            except sqlite3.OperationalError: pass
        return s._sch
    # given (kb/session.py, the working state): the things the question is about and, when the question names none, the concept
    # it asks: {"things": [...], "concept": name or None}. Then the names of the question are not asked for the thing.
    def learned(s, q, floor=0.8, own=1.0, given=None):   # the answer of the living graph (kb/graph.py): a path from the words of the question to a bond of a thing
        sch = s.school()
        if not sch: return None
        cw, shp, qs, wsh, cname = sch; idx, tstems, _ = s.titleindex(); ws = WORD.findall(q.lower()); w0 = ws[0] if ws else None
        w0 = next((w for w, rd in s.forms(q) if any(x[0] == "ask" for x in rd)), w0)      # the word that asks is the first one the teacher marked as asking ("А коли ...?", "У якому році ...?"), not the word the question begins with
        ask = qs.get(w0)                              # a word that asks and was never the first word of a lesson tells no shape: the other words of the question do ("році")
        known = set(wsh) | set().union(*cname.values())      # a word the school knows is never a stop word ("автор")
        qst = [t for t in dict.fromkeys(stems(q)) if t not in QSTOP or t in known]; best = None; s._paths = []; s._qst = qst; s._best = None
        E = s.felt(); Ew, Ea, Es = E["all"], E["ask"], E["shape"]; s._w0 = w0
        seen = sum(Ea.get((s._w0, sh), 0) for sh in ("year", "num", "name", "word"))                 # in how many questions that began so the model was told the shape of the answer
        npass = s.titleindex()[2]; big = max((math.log(2 + npass[a]) for a in s._wide[:3]), default=1.0)
        cands = getattr(s, "_cands", None); mine = given.get("things") if given else None; f0 = given.get("concept") if given else None
        if mine: cands = list(mine); s._nfirst = len(cands); s._share = {}; big = 1.0
        # How strongly a word speaks for a concept is judged among the concepts of one shape: "помер" stands near the cause of death
        # (a word) more often than near the date (a year), but of the years it means the date of death and nothing else.
        top = {}
        if cands:
            for f, words in cw.items():
                for t in qst:
                    if t in words: top[(t, shp[f])] = max(top.get((t, shp[f]), 0.0), words[t])
        s._tried = list(cands or s._wide[:1 if getattr(s, "_one", False) else 3])     # the things whose bonds are tried as the answer
        for rank, a in enumerate(s._tried):
            rest = [t for t in qst if t not in tstems[a]]
            if not rest and f0 is None: continue
            known_ = 1.0 if mine else 0.5 + 0.5 * math.log(2 + npass[a]) / big      # of namesakes, the long article is the known one; a thing of the state is no namesake in doubt
            # A thing of another name of the question ("Франко" next to «Захар Беркут») is no namesake in doubt: the association chose its
            # sense. It is the subject only when the question names a bond it has ("помер" - the story has no date of death).
            guest = bool(cands) and rank >= s._nfirst; place = "guest" if guest else str(min(rank, 2))     # which sense of the name this is: the first, the second, a later one, or a thing of another name
            if guest: known_ = 1.0; rank = 0
            # what the question asks for: its first word says it ("коли" - a year), and so do its other words ("довжина" stands near numbers)
            hint = [wsh[t] if t in wsh else Es[t] for t in rest if t in wsh or t in Es]; ask2 = {}; firm = max(ask.values()) if ask else 0.0      # "хто" asks for a name and nothing else; "яка" asks for anything, there the other words decide
            for sh in ("year", "num", "name", "word"):
                pa = ask[sh] if ask else 0.25; ask2[sh] = firm * pa + (1 - firm) * sum(h[sh] for h in hint) / len(hint) if hint else pa
                if seen: ask2[sh] = (ask2[sh] * OFTEN + Ea.get((s._w0, sh), 0)) / (OFTEN + seen)    # experience: the school's guess counts as five questions, every judged question as one
            # A bond, its witnesses and how much it is believed (kb/belief.py). Of the values of one concept of the thing the most
            # believed is said, and only when it is more likely true than false. The belief chooses among the values of one thing;
            # which thing is meant is for the path and the context.
            most = {}
            for f, b, v, k, n, fc, who, p in s.graph().execute("select concept, dst, val, key, n, fact, who, p from edge where src = ? and concept != ? and p >= 0.5", (a, IS)):
                if f not in most or p > most[f][4][4]: most[f] = (f, v, k, 1.0, (b, n, fc, who, p))
            rows = [r for r in most.values() if f0 is None or r[0] == f0]
            if given and given.get("all"): rows = [(f, None, None, 1.0, (None, 0, 0, None, 0.5)) for f in shp]      # asked(): what the words ask, whatever bonds the thing has
            for f, val, key, sure_, bond in rows:
                if f0 is not None:                           # the concept is the one asked a turn before: the question has no word for it and needs none
                    s._paths.append({"v": sure_ * known_ - 0.05 * rank, "concept": f, "val": val, "thing": a, "key": key, "bond": bond, "word": None, "named": False, "guest": False, "lex": 1.0, "shape": shp[f], "ask": 1.0, "known": known_, "place": "state"})
                    if best is None or s._paths[-1]["v"] > best[0]: best = (s._paths[-1]["v"], f, val, a, key, bond); top1 = s._paths[-1]
                    continue
                # The question names the concept itself ("довжина Дунаю") by as much of its name as it says: "офіційна" is a half of
                # "офіційна мова", "смерті" is a half of "дата смерті" and a half of "місце смерті". A whole name is a name.
                words = cw.get(f, {}); part = sum(t in cname[f] for t in rest) / len(cname[f]) if cname[f] else 0.0; named = part >= 1.0
                # or uses a word that the text uses about it; experience moves every such link up or down by a fifth for each time it was judged
                lex, by = max(((min(1.0, max(0.0, max(own * part if t in cname[f] else 0.0, words.get(t, 0.0) / (top.get((t, shp[f])) or 1.0)) + Ew.get((t, f), 0.0))), t) for t in rest), key=lambda x: x[0], default=(0.0, None))
                if lex <= 0: continue
                w = lex * (max(ask2[shp[f]], 0.8) if named and firm < 0.8 else ask2[shp[f]]) * sure_ * known_; v = w - 0.05 * rank
                v += 1e-6 * bond[4]                          # of two bonds that are otherwise alike, the more believed
                if guest: v += 1e-3 * s._share.get(a, 0.0)   # of two senses of one name, the likelier in the context
                s._paths.append({"v": v, "concept": f, "val": val, "thing": a, "key": key, "bond": bond, "word": by, "named": named, "guest": guest, "lex": lex, "shape": shp[f], "ask": ask2[shp[f]], "known": known_, "place": place})     # the path of this answer, link by link
                if best is None or v > best[0]: best = (v, f, val, a, key, bond); top1 = s._paths[-1]
        if not best or best[0] < floor: return None
        s._bond = best[5]; s._best = top1; return best[1], best[4], best[3], best[2]
    def asked(s, q, a):                              # the concept the words of the question ask of the thing a, as if it had every bond -> (concept, the score of the words) or (None, 0)
        s.learned(q, float("inf"), 1.0, {"things": [a], "concept": None, "all": True}); P = getattr(s, "_paths", None) or []
        t = max(P, key=lambda x: x["v"], default=None); return (t["concept"], float(t["v"])) if t else (None, 0.0)
    LOW = 0.3
    # What an answer says about itself, for the turn after it (kb/session.py): "thing" - the thing it is about, "concept" and
    # "dst" - the bond and the thing the bond leads to, when the graph answered. What is not known is None.
    def answer(s, q, sure=0.6, raw=False, floor=None, given=None):    # floor: the least score of a path of the graph that is said; None - the floor of the model (FLOOR, 0.8)
        if floor is None and not raw and given is None and os.environ.get("LIVE"):      # the choice (kb/choose.py), when it was fitted: the likelier of the two sides answers; its probability goes with the answer ("p"), the level stays the side's own
            if not hasattr(s, "_choice"): import choose; s._choice = choose.load(s.d)
            if s._choice is not None: return s._choice.pick(s, q)
        terms = s.qterms(q); kind = s.kind2(q); qs = set(stems(q))
        LIVE = bool(os.environ.get("LIVE")); fa = s.focus(terms)
        s._aq = None; s.assoc(q)
        if os.environ.get("NAMES") or LIVE: fa = s.byname(q)
        if given and given.get("things"):                   # the state says what the question is about: its articles are read, its bonds are tried
            fa = list(given["things"])[:3]
            for a in fa: s._cov[a] = 1.0
        if LIVE and not raw and s.graph() is not None:      # the living graph answers first; the reader, when no path of the graph is strong enough
            bx = s.learned(q, float(os.environ.get("FLOOR", 0.8)) if floor is None else floor, float(os.environ.get("OWN", 1.0)), given)
            if bx:                                          # the answer is the thing the bond leads to; it is a fact when the bond is believed enough (FACT in kb/graph.py)
                # a fact is said as a fact when the bond is believed (FACT in kb/graph.py) and the path to it is strong: a true bond that
                # the question hardly points at (the choice may still say it, kb/choose.py) is a guess about the question
                field, key, a, val = bx; b, wit, fc, _, bel = s._bond; lv = "sure" if fc and s._best["v"] >= float(os.environ.get("FLOOR", 0.8)) else "doubt"
                if b is not None: key = s.label(b)
                return {"key": key, "answer": f"{field}: {val}", "source": s.name(a), "articles": 1, "conf": bel, "level": lv, "confirmed": key if lv == "sure" else None, "others": [], "passages": 1,
                        "forms": {key: 1}, "kind": kind, "bond": field, "witnesses": wit, "thing": a, "concept": field, "dst": b}
        if given and (given.get("concept") or given.get("graph")): return None      # the concept of the turn before is a bond of the graph: the reader has no words to look for; "graph": only the graph is asked (kb/compose.py)
        # the reader: only now are the passages looked for, by the words and by the meaning. A question the graph answered never pays for it
        # When the state says the thing, only its own articles are read: the few words of "А де він помер?" would find the deaths of others.
        mine = bool(given and given.get("things")); ps = {}; V = s.vec(); qv = s.qvec(q) if V else None; NV = int(os.environ.get("NVEC", 40))
        if not mine:
            top = sorted(terms, key=lambda t: -s.idf(t)); ps = dict.fromkeys(p for p, _ in s.search(terms, 60))
            for n in sorted({len(top), 3, 2}, reverse=True):
                if 1 < n <= len(top): ps.update(dict.fromkeys(s.count(top[:n], 80)))
            if qv is not None and NV: ps.update(dict.fromkeys(p for p, _ in V.near(qv, NV)))    # the second way in: passages near in meaning
        for a in fa:
            p0, n = s.t.execute("select p0, np from art where id = ?", (a,)).fetchone(); ps.update(dict.fromkeys(range(p0, p0 + min(n, 80))))
        # a common word of the question ("was born", "died") finds nothing in the search, but it tells which fact is asked
        terms = [t for t in dict.fromkeys(stems(q)) if t not in QSTOP and s.df(t) > 0] or terms; T = set(terms); tot = sum(s.idf(t) for t in terms) or 1.0
        # A soft match: a sentence that says "похований" speaks of what "помер" asks. Only the common words of the question
        # are widened (a name has namesakes, not synonyms); a near word counts for as much as it is near.
        soft = {}; TAU = float(os.environ.get("SOFT", 0.72)); SK = int(os.environ.get("SOFTK", 8))
        if V is not None and TAU > 0:
            for w in WORD.findall(q):
                t = stem(w)
                if not w[0].islower() or w[0].isdigit() or t in QSTOP or t not in T: continue
                for w2, c in V.close(w, SK, TAU):
                    t2 = stem(w2)
                    if t2 not in T and t2 not in QSTOP and c > soft.get(t2, (None, 0))[1]: soft[t2] = (t, c)
        votes = {}; best = {}; shown = {}; forms = {}; sig = {}; fits = FITS[kind]; p0s = {a: s.t.execute("select p0 from art where id = ?", (a,)).fetchone()[0] for a in fa}
        idx, tstems, _ = s.titleindex(); fact = T - set().union(*[set(tstems[a]) for a in fa]) if fa else set()
        size = {a: math.log(2 + s.t.execute("select np from art where id = ?", (a,)).fetchone()[0]) for a in fa}       # of namesakes, the long article is the known one
        size = {a: v / max(size.values()) for a, v in size.items()}
        for p in ps:
            art = int(s.P[p, 1]); tst = set(stems(s.title(p))) & T if art in fa else set()
            for snt, words, sorts in s.read(p):
                st = [stem(w) for w in words]; sst = set(st)
                hit = {t: 1.0 for t in terms if t in sst or t in tst}
                for x in sst & soft.keys() if soft else ():
                    t, c = soft[x]
                    if c > hit.get(t, 0): hit[t] = c
                cov = sum(s.idf(t) * c for t, c in hit.items()) / tot
                if cov < 0.5: continue
                here = {x for x in sst if x in fact or (x in soft and soft[x][0] in fact)}
                said = not fact or bool(here)                               # does the sentence say what is asked, or does it only name the subject?
                pos = [i for i, x in enumerate(st) if x in (here or T)]; w = cov * cov * (1 if said else 0.3)
                for i, (wd, x, so) in enumerate(zip(words, st, sorts)):
                    if x in qs or x in QSTOP or x in soft or (len(wd) < 2 and not wd.isdigit()) or so not in fits: continue      # a word of one letter is no answer; a number of one digit is
                    if kind in ("name", "place"):
                        if s.df(x) > (0.001 if i == 0 else 0.02) * s.np or x in tst: continue      # the first word of a sentence is a name only when it is rare; the subject itself is not the answer
                    elif kind == "any" and s.df(x) > 0.03 * s.np: continue
                    d = min((abs(i - j) for j in pos), default=3)
                    v = w / (1 + d / 4) * (2 if kind == "any" and so in NAMES and i > 0 else 1) * (1 + 3 * s._cov.get(art, 0) * size.get(art, 1) if art in fa else 1)
                    va = votes.setdefault(x, {}); fx = forms.setdefault(x, {}); fx[wd] = fx.get(wd, 0) + 1
                    g = sig.setdefault(x, [0.0, 0.0, 0, 9.0, 0.0, 0.0])        # focus vote, near and said, full sentences, least distance, lead of the focus article, plain vote
                    if art in fa: g[0] = max(g[0], v); g[4] = max(g[4], 1.0 / (1 + p - p0s[art]))
                    if said and d <= 2: g[1] = max(g[1], w)
                    if cov > 0.99: g[2] += 1
                    g[3] = min(g[3], d); g[5] = max(g[5], w / (1 + d / 4))
                    if v > va.get(art, 0): va[art] = v
                    if v > best.get(x, (0,))[0]: best[x] = (v, p, snt, i, sorts); shown[x] = wd
        if not votes: return None
        sc = {k: sum(sorted(v.values(), reverse=True)[:10]) * s.idf(k) for k, v in votes.items()}
        keys = sorted(sc, key=lambda k: -sc[k])[:40]; tots = sum(sc[k] for k in keys) or 1.0
        F = np.array([[math.log(1e-6 + sc[k] / s.idf(k)), sc[k] / tots, math.log(1 + len(votes[k])), s.idf(k), sig[k][0], sig[k][1], math.log(1 + sig[k][2]), sig[k][3],
                       sig[k][4], sig[k][5], max(votes[k].values()), 1.0 if fa else 0.0, float(i == 0), 1.0 / (1 + i)] for i, k in enumerate(keys)])
        if V is not None and not os.environ.get("NOVECSIGN"):          # two signs from the vectors: is the sentence about the question, is the fact of the asked sort
            tw = s.qtype(q); tx = V.word(tw)[0] if tw else None
            F = np.hstack([F, np.array([[float(V.place(V.text(best[k][2])) @ qv) if qv is not None else 0.0, float(V.word(shown[k])[0] @ tx) if tx is not None else 0.0] for k in keys])])
        if raw: return keys, F, shown
        R = s.reader()
        if R is not None and len(R["mu"]) != F.shape[1]: raise ValueError(f"the reader was fitted on {len(R['mu'])} signs and the store gives {F.shape[1]}: the vectors were on at the fit and are off now, or the other way (NOVEC, NOVECSIGN); fit the reader again, or NOREADER=1")
        if R is not None:                                   # the learned reader: a few dozen numbers weigh the signs of every candidate
            pr, o = liked(F, R["mu"], R["sd"], R["w"][kind])
            rk = [keys[i] for i in o]; k = rk[0]; conf = float(pr[o[0]]); sure = R["sure"]; next_ = float(pr[o[1]]) if len(o) > 1 else 0.0
        else:
            rk = keys; k = rk[0]; conf = sc[k] / (sc[k] + (sc[rk[1]] if len(rk) > 1 else 0)); next_ = 1.0 - conf
        thing = s.thing(fa, rk, pr[o] if R is not None else None, tstems) if os.environ.get("THINGS") and kind not in ("year", "num") else None
        # Three levels of knowing. Sure: the vote is clear and two articles or more agree. Doubt: there is a best guess.
        # None: the guess is as good as a coin lost (measured on the lessons: confidence under 0.3 or one article only -> 1 right of 20).
        ok = conf >= sure and len(votes[k]) >= 2; level = "sure" if ok else "none" if conf < s.LOW or len(votes[k]) < 2 else "doubt"
        if thing: shown = dict(shown); shown[k] = thing
        _, _, snt, i, sorts = best[k]; sp = [m.span() for m in WORD.finditer(snt)]              # the name that stands right before the answer: "Тараса" before "Шевченка"
        fore = snt[sp[i - 1][0]:sp[i - 1][1]] if i > 0 and sorts[i - 1] in NAMES and snt[sp[i - 1][1]:sp[i][0]].isspace() else None
        return {"key": shown[k], "answer": best[k][2], "source": s.title(best[k][1]), "articles": len(votes[k]), "conf": conf, "level": level,
                "confirmed": shown[k] if ok else None, "others": [shown[x] for x in rk[1:4]], "passages": len(ps), "forms": forms[k], "kind": kind, "next": next_, "fore": fore,
                "thing": fa[0] if given and given.get("things") else getattr(s, "_named", None), "concept": None, "dst": None}
    # Saying it. The question is turned into a statement and the fact is put in. Nothing is generated: the words are
    # the user's own, the fact is the reader's. The fact is given in its dictionary form: of all the forms seen in the
    # store, the one that titles of articles use most (a title stands in the nominative).
    def titlewords(s):                                  # stem -> {first word of a title: in how many titles}: a table on the disk (kb/disk.py)
        if not hasattr(s, "_tw"): s.titleindex(); s._tw = disk.First(s._tc)
        return s._tw
    def lemma(s, forms):                                # the form of a word an answer is said in: the language chooses it (lang/), from the forms that were read and the first words of the titles with the same key
        return L.first_form(forms, s.titlewords().get(stem(next(iter(forms))), {}))
    def say(s, q, r):                                  # the answer as a sentence: the language makes it (lang/)
        return L.say(q, r["kind"], r["key"] if r["kind"] in ("year", "num") or r.get("bond") else s.lemma(r["forms"]))
if __name__ == "__main__":
    import time
    kb = KB("data/kb", "data/tok.json")
    for q in sys.argv[1:]:
        t0 = time.time(); r = kb.answer(q); dt = time.time() - t0
        if not r: print(f"? {q}\n  {L.T['nothing']}"); continue
        print(f"? {q}\n  {r['key']}{'' if r['confirmed'] else '  ' + L.T['unsure']}\n  {r['answer']}\n  [{L.T['article']}: {r['source']}; {L.T['votes']}: {r['articles']}; {L.T['sure']} {r['conf']:.2f}; {L.T['others']}: {', '.join(r['others'])}; {dt*1000:.0f} {L.T['ms']}]")
