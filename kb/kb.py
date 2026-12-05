# kb.py - the knowledge store at work: search it, answer a question from it, check the answer against it.
# Nothing here is learned. The knowledge is the encyclopedia on disk; this file only knows how to look things up.
#   pass 1  search the whole store with the words of the question, take the best sentence
#   pass 2  find the article the question is about (its title is inside the question), read that article for the fact
#   check   the answer must be of the right kind (a year for "when") and must be confirmed by a second, different passage
import os, re, math, sqlite3, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import Tok, stems, stem, WORD
from near import Near
QSTOP = set(stems("коли хто що який яка яке які якій якому якого яку де куди звідки скільки чому як чи це є був була було були у в на і та й з із зі до від для за про по під над при не а але або році року рік роки час назва назву називається автор автором авторка"))
PLACE = set("в у на с м села селі село місті місто міста містечку містечко поблизу біля хуторі".split())
YEAR = re.compile(r"\b\d{3,4}\b"); NUM = re.compile(r"\d")
OFTEN = 5                                              # a shared link of experience (a word, a question word) is full after so many different questions
def spread_on():                                       # association (kb/spread.py) is a part of the living graph: LIVE=1 turns it on, SPREAD=0 turns it off
    v = os.environ.get("SPREAD"); return v != "0" and bool(v or os.environ.get("LIVE"))
class KB:
    def __init__(s, d, tokp):
        s.d = d; s.c = sqlite3.connect(d + "/kb.sqlite"); s.c.execute("pragma cache_size=-200000")
        s.c.execute("create virtual table if not exists temp.fv using fts5vocab(main, f, row)")
        s.tok = np.memmap(d + "/tok.u16", dtype=np.uint16, mode="r"); s.P = np.memmap(d + "/pass.u32", dtype=np.uint32, mode="r").reshape(-1, 2)
        s.np = len(s.P); s.tk = Tok(tokp); s._df = {}
    def df(s, t):
        if t not in s._df: r = s.c.execute("select doc from temp.fv where term = ?", (t,)).fetchone(); s._df[t] = r[0] if r else 0
        return s._df[t]
    def idf(s, t): d = s.df(t); return math.log(1 + (s.np - d + 0.5) / (d + 0.5))
    def toks(s, p): a = int(s.P[p, 0]); b = int(s.P[p + 1, 0]) if p + 1 < s.np else len(s.tok); return s.tok[a:b]
    def sents(s, p): return [x for x in s.tk.decode(s.toks(p)).split("\n") if x]
    def title(s, p): return s.c.execute("select title from art where id = ?", (int(s.P[p, 1]),)).fetchone()[0]
    def qterms(s, q):
        ts = [t for t in dict.fromkeys(stems(q)) if t not in QSTOP]
        keep = [t for t in ts if 0 < s.df(t) < 0.03 * s.np]              # a word in more than 3% of passages finds nothing
        return keep or [t for t in ts if s.df(t) > 0]
    def search(s, terms, n=40, col=None, require=()):
        q = " OR ".join(f'"{t}"' for t in terms)
        if require: q = " AND ".join(f'"{t}"' for t in require) + (f" AND ({q})" if terms else "")
        elif not terms: return []
        if col: q = f"{col} : ({q})"
        try: return [(r[0] - 1, -r[1]) for r in s.c.execute("select rowid, bm25(f, 4.0, 1.0) from f where f match ? order by 2 limit ?", (q, n))]
        except sqlite3.OperationalError: return []
    def count(s, terms, limit=50):                                      # passages that hold all the terms
        q = " AND ".join(f'"{t}"' for t in terms)
        return [r[0] - 1 for r in s.c.execute("select rowid from f where f match ? limit ?", (q, limit))]
    def kind(s, q):
        ql = q.lower()
        if re.search(r"\bколи\b|як(ому|ого) ро", ql): return "year"
        if re.search(r"\bскільки\b|\bвисот|\bтемператур|\bшвидкіст|\bдовжин|\bплощ", ql): return "num"
        return "any"
    def cands(s, q, terms, passages, focus=(), top=10):
        kind = s.kind(q); out = []
        for rank, (p, sc) in enumerate(passages):
            art = int(s.P[p, 1]); tst = set(stems(s.title(p))); infocus = art in focus
            fact = [t for t in terms if t not in tst] if infocus else terms       # inside the article in question its title goes without saying
            for snt in s.sents(p):
                ss = set(stems(snt)); v = sum(s.idf(t) for t in terms if t in ss or (infocus and t in tst)) + (0 if infocus else 0.6 * sum(s.idf(t) for t in terms if t not in ss and t in tst))
                if fact and not any(t in ss for t in fact): v *= 0.5
                ok = (kind == "year" and YEAR.search(snt)) or (kind == "num" and NUM.search(snt)) or kind == "any"
                if not ok: v *= 0.4
                if infocus: v *= 1.15 + 0.25 / (1 + rank)                          # the opening of an article defines its subject
                else: v -= 0.01 * rank
                v -= 0.002 * max(0, len(snt) - 200)
                out.append((v, p, snt))
        out.sort(key=lambda x: -x[0]); return out[:top]
    def titleindex(s):                                  # stem of a title word -> the articles whose title has it
        if not hasattr(s, "_ti"):
            import pickle; f = os.path.join(os.path.dirname(s.c.execute("pragma database_list").fetchone()[2]), "titleindex.pkl")
            if os.path.exists(f): s._ti = pickle.load(open(f, "rb"))
            else:
                idx = {}; ts = {}; npass = {}
                for a, t, n in s.c.execute("select id, title, np from art"):
                    st = tuple(dict.fromkeys(stems(t))); ts[a] = st; npass[a] = n
                    for x in st: idx.setdefault(x, []).append(a)
                s._ti = (idx, ts, npass); pickle.dump(s._ti, open(f, "wb"))
        return s._ti
    def focus(s, terms):                                # articles whose title is inside the question (one extra word allowed for two-word matches)
        idx, tst, npass = s.titleindex(); got = {}; T = set(terms); s._cov = {}; tot = sum(s.idf(t) for t in T) or 1
        for t in sorted(T, key=lambda t: len(idx.get(t, ())))[:3]:
            for a in idx.get(t, ())[:200000]:
                if a in got: continue
                ts = set(tst[a]); hit = ts & T
                if ts <= T or (len(hit) >= 2 and len(ts - T) <= 1):
                    got[a] = sum(s.idf(x) for x in hit) - 2.0 * len(ts - T) + 0.8 * math.log(1 + npass[a]); s._cov[a] = sum(s.idf(x) for x in hit) / tot
        s._wide = sorted(got, key=lambda a: -got[a])[:8]; return s._wide[:3]
    def thing(s, fa, rk, pr, tstems):                   # the answer is a thing, not a word: the words the reader likes are names of the things the subject links to
        A = getattr(s, "_as", None) if getattr(s, "_aq", None) is not None and spread_on() else None; lit = {a: v for a, v, _ in A["things"]} if A else {}
        if (not fa and not lit) or pr is None: return None
        if not hasattr(s, "_g"):
            f = s.d + "/links/off.i64"; s._g = (np.fromfile(f, np.int64), np.memmap(s.d + "/links/dst.i32", dtype=np.int32, mode="r")) if os.path.exists(f) else None
        if s._g is None: return None
        off, dst = s._g; w = {k: float(pr[i]) for i, k in enumerate(rk)}; w = dict(sorted(w.items(), key=lambda x: -x[1])[:10]); top = rk[0]; sc = {}
        near = {int(x) for f in fa for x in dst[int(off[f]):int(off[f + 1])]} | set(lit)                 # the things the subject links to, and the things the question brings to mind
        for x in near:
            ts = set(tstems.get(x, ())); m = [t for t in ts if t in w]
            if m and x not in fa: sc[x] = (sum(w[t] for t in m) * len(m) / len(ts), top in m, lit.get(x, -1e9))      # the votes of all its names, by the share of the name they make
        if not sc: return None
        o = sorted(sc, key=lambda x: (-sc[x][0], -sc[x][2]))
        if not sc[o[0]][1] or (len(o) > 1 and sc[o[1]][0] >= sc[o[0]][0] * 0.999 and sc[o[1]][2] >= sc[o[0]][2]): return None     # the reader's own first word must be one of its names; of equal things the more associated one; a full tie is no answer
        return re.sub(r"\s*\(.*?\)", "", s.c.execute("select title from art where id = ?", (o[0],)).fetchone()[0])
    def assoc(s, q):                                    # association (kb/spread.py): the senses of the names in context, the things where the lights meet
        if not spread_on(): return None
        if getattr(s, "_aq", None) != q:
            if not hasattr(s, "_sp"):
                from spread import Spread
                s._sp = Spread(s) if os.path.exists(s.d + "/links/names.sqlite") else None
            s._aq = q; s._as = s._sp.think(q, top=300) if s._sp else None
        return s._as
    def graph(s):
        if not hasattr(s, "_gr"):
            f = s.d + "/graph.sqlite"; s._gr = sqlite3.connect(f) if os.path.exists(f) else None
        return s._gr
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
            if g is not None and os.environ.get("EXP") != "0":
                try: rows = g.execute("select kind, a, b, sum(v) from (select kind, a, b, q, case when sum(sign) > 0 then 1 when sum(sign) < 0 then -1 else 0 end v from feel group by kind, a, b, q) group by kind, a, b").fetchall()
                except sqlite3.OperationalError: rows = []
                for kind, a_, b_, net in rows:
                    if kind == "word": s._felt["word"][(a_, b_)] = max(-OFTEN, min(OFTEN, net)) / OFTEN       # 0: judged both ways, it does not hold
                    elif kind == "ask" and net > 0: s._felt["ask"][(a_, b_)] = net
                sch = s.school(); W = s._felt["word"]; L = s._felt["lent"] = Near(s.d).spread(W, sch[1] if sch else None)
                A = s._felt["all"] = {k: max(-1.0, min(1.0, W.get(k, 0.0) + (L[k][0] if k in L else 0.0))) for k in set(W) | set(L)}
                if sch and Near(s.d).on():
                    for (t, f), v in A.items():
                        if v > 0 and f in sch[1]: h = s._felt["shape"].setdefault(t, dict.fromkeys(("year", "num", "name", "word"), 0.0)); h[sch[1][f]] += v
                    for h in s._felt["shape"].values():
                        n = sum(h.values())
                        for k in h: h[k] /= n
        return s._felt
    def byname(s, q):                                   # the book of names: which thing people mean by the name that stands in the question
        if not hasattr(s, "_names"):
            f = s.d + "/links/names.sqlite"; s._names = sqlite3.connect(f) if os.path.exists(f) else None
        s._one = False; s._lit = None; s._cands = None; s._name = None       # _name: the name read from the question, the things that carry it, those of them that stay (kb/exam.py looks at it)
        if s._names is None: return s._wide[:3]
        ws = [w for w in re.findall(r"[\w'’-]+", q)]; best = None; near = {}; A = s.assoc(q)
        for n in range(min(4, len(ws)), 0, -1):                                    # a name written as a name: a capital letter past the first word; the longest wins
            for i in range(len(ws) - n + 1):
                if not any(w[:1].isupper() for j, w in enumerate(ws[i:i + n]) if i + j > 0): continue
                rows = s._names.execute("select art, n from name where name = ?", (" ".join(ws[i:i + n]).lower(),)).fetchall(); tot = sum(r[1] for r in rows)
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
            for a, k in rows: lit[a] = sum(n for key, n in g.execute("select key, n from edge where src = ? and concept = 'це'", (a,)) if key in ctx)
        # where its own words do not tell the things apart, the links to the other names of the question do (near, from the association)
        named = [a for a, k in sorted(rows, key=lambda r: (-lit.get(r[0], 0), -near.get(r[0], 0.0), -r[1]))][:3]; s._lit = lit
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
    def key(s, q, snt):                                                 # what in the answer is new against the question
        kind = s.kind(q); qs = set(stems(q))
        if kind == "year": return [m for m in YEAR.findall(snt) if stem(m) not in qs][:3]
        if kind == "num": return [stem(m) for m in re.findall(r"\d+", snt) if stem(m) not in qs][:3]
        return list(dict.fromkeys(stem(w) for w in WORD.findall(snt)[1:] if w[0].isupper() and stem(w) not in qs))[:4]
    def support(s, terms, k):                                           # how many passages hold the subject of the question and this fact together
        anchor = sorted(terms, key=lambda t: -s.idf(t))[:3]
        return len(s.count(anchor + [k], 30))
    def ask(s, q, passes=2, check=True):
        terms = s.qterms(q); found = s.search(terms, 40); c = s.cands(q, terms, found)
        if passes > 1:
            fa = s.focus(terms)
            for a in fa:
                p0, n = s.c.execute("select p0, np from art where id = ?", (a,)).fetchone()
                c += s.cands(q, terms, [(p, 0) for p in range(p0, p0 + min(n, 300))], set(fa))
            c = sorted(c, key=lambda x: -x[0])[:10]
        if not c: return None
        if check:                                                       # a vote: the fact that most passages agree on wins
            best = None; memo = {}
            for v, p, snt in c[:8]:
                for k in s.key(q, snt):
                    if k not in memo: memo[k] = s.support(terms, k)
                    if memo[k] >= 3 and (best is None or v > best[0]): best = (v, p, snt, k, memo[k])
            if best: return {"answer": best[2], "source": s.title(best[1]), "confirmed": f"{best[3]} ({best[4]} абзаців)", "score": best[0], "top": [x[2] for x in c], "found": found}
        v, p, snt = c[0]; return {"answer": snt, "source": s.title(p), "confirmed": None, "score": v, "top": [x[2] for x in c], "found": found}
    # The reader. It does not pick a sentence, it picks a fact: every word that could be the answer collects votes from
    # the sentences that hold the words of the question; one article gives one vote; the closer to those words, the stronger.
    # The same count is the check: an answer that few independent articles agree on is given as "not sure".
    def kind2(s, q):
        ql = q.lower()
        if re.search(r"\bколи\b|як(ому|ого) ро", ql): return "year"
        if re.search(r"\bскільки\b|^\s*як\w+ (висот|температур|швидкіст|довжин|площ)", ql): return "num"
        if re.search(r"^\s*де\b", ql): return "place"
        if re.search(r"^\s*хто\b|\bяке місто\b", ql): return "name"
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
        m = re.match(r"(?i)^\s*як(?:а|ий|е|і)\s+(?:най\w+\s+)?(\w+)", q)
        return m.group(1) if m and not re.search(r"(ий|ій|ша|ще|ші|на|не|ні|ва|ве)$", m.group(1)) else None
    def reader(s):
        if not hasattr(s, "_rd"):
            f = os.path.join(os.path.dirname(s.c.execute("pragma database_list").fetchone()[2]), "reader.npz")
            fx = f[:-4] + "-exp.npz"                    # the reader fitted again on everything the model was told (kb/exp.py refit); a part of the living graph, off with EXP=0
            if os.environ.get("LIVE") and os.environ.get("EXP") != "0" and os.path.exists(fx): f = fx
            s._rd = dict(np.load(f, allow_pickle=True)) if os.path.exists(f) and not os.environ.get("NOREADER") else None
            if s._rd: s._rd["w"] = s._rd["w"].item(); s._rd["sure"] = float(s._rd["sure"])
        return s._rd
    # The card index (kb/cards.py): ready facts read from the first lines of the articles when the store was built.
    CARD = (("year", r"народи", "born"), ("year", r"помер|смерт|загину", "died"), ("place", r"народи", "born_at"),
            ("name", r"написа|автор|створи|намалюва|зня|склав|склала", "author"), ("any", r"столиц", "capital"))
    # Cards from the infobox of an article (kb/boxes.py): field = value. The field is found by the words of the question:
    # "висота Говерли" -> the article "Говерла", the field "висота". A few verbs point to a field with another name.
    SYN = {"помер": "смерт", "загин": "смерт", "народи": "народж", "написа": "автор", "зня": "режис", "намалю": "автор художн", "похова": "похован", "заснув": "заснов",
           "столиц": "capital", "валют": "currency", "площ": "area", "висот": "elevation", "мов": "languages"}
    def box(s, q, kind, fa, terms):
        try: s.c.execute("select 1 from box limit 1")
        except sqlite3.OperationalError: return None
        idx, tstems, _ = s.titleindex()
        for a in fa:
            fact = [t for t in terms if t not in tstems[a]]
            if not fact: continue
            want = set()
            for t in fact: want.add(t[:5]); want.update(x[:5] for x in s.SYN.get(t, "").split())
            best = None
            for field, val in s.c.execute("select field, val from box where art = ?", (a,)):
                fs = [x[:5] for x in stems(field)]; hit = sum(x in want for x in fs)
                if not hit: continue
                if kind == "year":
                    m = re.search(r"\b(\d{4})\b", val) or re.search(r"\b(\d{3})\b", val)
                    if not m or "місце" in field: continue
                    key = m.group(1)
                elif kind == "place":
                    if "місце" not in field and "розташ" not in field: continue
                    key = re.split(r"[,(;]", val)[0].strip()
                elif kind == "num":
                    m = re.search(r"\d[\d  ]*(?:[.,]\d+)?", val)
                    if not m: continue
                    key = m.group(0).strip()
                else:
                    if "дата" in field or "місце" in field: continue
                    key = re.split(r"[,(;/]", val)[0].strip()
                    if kind == "name" and (not key[:1].isupper() or re.search(r"\d", key)): continue      # "who" is answered by a name, not by a date
                if not key or len(key) > 60: continue
                v = hit - 0.01 * len(field)
                if best is None or v > best[0]: best = (v, field, key, val)
            if best: return best[1], best[2], a, best[3]
        return None
    def card(s, q, kind, fa, terms):
        try: s.c.execute("select 1 from card limit 1")
        except sqlite3.OperationalError: return None
        qs = " ".join(stems(q)); T = set(terms); get = lambda a, w: s.c.execute("select val from card where art = ? and what = ?", (a, w)).fetchone()
        for k, pat, what in s.CARD:
            if k != kind or not re.search(pat, qs): continue
            if what == "author":                            # of several works with one name, the question names the kind: a novel is written, a film is shot
                best = None
                for i, a in enumerate(fa):
                    r = get(a, "author"); g = get(a, "genre")
                    if not r: continue
                    v = (3 if g and g[0] in T else 0) + (2 if g and ((g[0] in ("фільм", "кінофі")) == bool(re.search(r"зня", qs))) and ((g[0] == "картин") == bool(re.search(r"намалюва", qs))) else 0) - 0.1 * i
                    if best is None or v > best[0]: best = (v, r[0], a)
                if best: return what, best[1], best[2]
                continue
            for a in fa:
                r = get(a, what)
                if r: return what, r[0], a
            if what == "capital":                           # no card on the country: the card of the city names the country
                for rank in range(4):
                    for t in terms:
                        r = s.c.execute("select card.art from card join art on art.id = card.art where what = 'capital_of' and val = ? order by np desc limit 1", (f"{t} {rank}",)).fetchone()
                        if r: return what, s.c.execute("select title from art where id = ?", (r[0],)).fetchone()[0].split(" (")[0], r[0]
        return None
    # What the store learned at school (kb/teach.py): the words that the text uses near every field of the cards, and what
    # a question word asks for. With it the field is found without a rule: "написав" points to "автор" because the texts say so.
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
                sh = dict(s.c.execute("select name, shape from concept")); qs = {}
                for w, k, pr in s.c.execute("select word, shape, p from qshape"): qs.setdefault(w, {})[k] = pr
                wsh = {x: dict(zip(("year", "num", "name", "word"), v)) for x, *v in s.c.execute("select stem, year, num, name_, word from wshape")}
                s._sch = (cw, sh, qs, wsh, {f: set(stems(f)) for f in sh}); s._fact = False
                try: s.c.execute("select 1 from fact limit 1"); s._fact = not os.environ.get("NOFACT")
                except sqlite3.OperationalError: pass
            except sqlite3.OperationalError: pass
        return s._sch
    def learned(s, q, floor=0.8, own=1.0, live=False):
        sch = s.school()
        if not sch: return None
        cw, shp, qs, wsh, cname = sch; idx, tstems, _ = s.titleindex(); ws = WORD.findall(q.lower()); ask = qs.get(ws[0]) if ws else None
        known = set(wsh) | set().union(*cname.values())      # a word the school knows is never a stop word ("автор")
        qst = [t for t in dict.fromkeys(stems(q)) if t not in QSTOP or t in known]; best = None; s._paths = []; s._qst = qst; s._best = None
        E = s.felt() if live else {"all": {}, "ask": {}, "shape": {}}; Ew, Ea, Es = E["all"], E["ask"], E["shape"]; s._w0 = ws[0] if ws else None
        seen = sum(Ea.get((s._w0, sh), 0) for sh in ("year", "num", "name", "word"))                 # in how many questions that began so the model was told the shape of the answer
        npass = s.titleindex()[2]; big = max((math.log(2 + npass[a]) for a in s._wide[:3]), default=1.0)
        cands = getattr(s, "_cands", None) if live else None
        # How strongly a word speaks for a concept is judged among the concepts of one shape: "помер" stands near the cause of death
        # (a word) more often than near the date (a year), but of the years it means the date of death and nothing else.
        top = {}
        if cands:
            for f, words in cw.items():
                for t in qst:
                    if t in words: top[(t, shp[f])] = max(top.get((t, shp[f]), 0.0), words[t])
        s._tried = list(cands or s._wide[:1 if live and getattr(s, "_one", False) else 3])     # the things whose bonds are tried as the answer
        for rank, a in enumerate(s._tried):
            rest = [t for t in qst if t not in tstems[a]]
            if not rest: continue
            known_ = 0.5 + 0.5 * math.log(2 + npass[a]) / big      # of namesakes, the long article is the known one
            # A thing of another name of the question ("Франко" next to «Захар Беркут») is no namesake in doubt: the association chose its
            # sense. It is the subject only when the question names a bond it has ("помер" - the story has no date of death).
            guest = bool(cands) and rank >= s._nfirst; place = "guest" if guest else str(min(rank, 2))     # which sense of the name this is: the first, the second, a later one, or a thing of another name
            if guest: known_ = 1.0; rank = 0
            # what the question asks for: its first word says it ("коли" - a year), and so do its other words ("довжина" stands near numbers)
            hint = [wsh[t] if t in wsh else Es[t] for t in rest if t in wsh or t in Es]; ask2 = {}; firm = max(ask.values()) if ask else 0.0      # "хто" asks for a name and nothing else; "яка" asks for anything, there the other words decide
            for sh in ("year", "num", "name", "word"):
                pa = ask[sh] if ask else 0.25; ask2[sh] = firm * pa + (1 - firm) * sum(h[sh] for h in hint) / len(hint) if hint else pa
                if seen: ask2[sh] = (ask2[sh] * OFTEN + Ea.get((s._w0, sh), 0)) / (OFTEN + seen)    # experience: the school's guess counts as five questions, every judged question as one
            if live:                                        # the living graph (kb/graph.py): a bond, its witnesses and how much it is believed (kb/belief.py)
                # Of the values of one concept of the thing the most believed is said, and only when it is more likely true than
                # false. The belief chooses among the values of one thing; which thing is meant is for the path and the context.
                most = {}
                for f, b, v, k, n, fc, who, p in s.graph().execute("select concept, dst, val, key, n, fact, who, p from edge where src = ? and concept != 'це' and p >= 0.5", (a,)):
                    if f not in most or p > most[f][4][4]: most[f] = (f, v, k, 1.0, (b, n, fc, who, p))
                rows = list(most.values())
            else:
                rows = [(f, v, k, 1.0, None) for f, v, k in s.c.execute("select concept, val, key from know where art = ?", (a,))]
                if s._fact: rows += [(f, v, v, pr, None) for f, v, pr in s.c.execute("select concept, val, prec from fact where art = ?", (a,))]     # the cards the store wrote itself (kb/fill.py)
            for f, val, key, sure_, bond in rows:
                words = cw.get(f, {}); named = any(t in cname[f] for t in rest)                 # the question names the concept itself ("довжина Дунаю")
                # or uses a word that the text uses about it; experience moves every such link up or down by a fifth for each time it was judged
                lex, by = max(((min(1.0, max(0.0, (own if t in cname[f] else words.get(t, 0.0) / (top.get((t, shp[f])) or 1.0)) + Ew.get((t, f), 0.0))), t) for t in rest), key=lambda x: x[0], default=(0.0, None))
                if lex <= 0: continue
                w = lex * (max(ask2[shp[f]], 0.8) if named and firm < 0.8 else ask2[shp[f]]) * sure_ * known_; v = w - 0.05 * rank
                if bond: v += 1e-6 * bond[4]                 # of two bonds that are otherwise alike, the more believed
                if guest: v += 1e-3 * s._share.get(a, 0.0)   # of two senses of one name, the likelier in the context
                s._paths.append({"v": v, "concept": f, "val": val, "thing": a, "key": key, "bond": bond, "word": by, "named": named, "guest": guest, "lex": lex, "shape": shp[f], "ask": ask2[shp[f]], "known": known_, "place": place})     # the path of this answer, link by link
                if best is None or v > best[0]: best = (v, f, val, a, key, bond); top1 = s._paths[-1]
        if not best or best[0] < floor: return None
        s._bond = best[5]; s._best = top1; return best[1], best[4], best[3], best[2]
    LOW = 0.3
    def answer(s, q, sure=0.6, raw=False, floor=None):    # floor: the least score of a path of the graph that is said; None - the floor of the model (FLOOR, 0.8)
        if floor is None and not raw and os.environ.get("LIVE"):      # the choice (kb/choose.py), when it was fitted: the likelier of the two sides answers, and its probability is the level
            if not hasattr(s, "_choice"): import choose; s._choice = choose.load(s.d)
            if s._choice is not None: return s._choice.pick(s, q)
        terms = s.qterms(q); kind = s.kind2(q); qs = set(stems(q)); T = set(terms); tot = sum(s.idf(t) for t in terms) or 1.0
        top = sorted(terms, key=lambda t: -s.idf(t)); ps = dict.fromkeys(p for p, _ in s.search(terms, 60))
        for n in sorted({len(top), 3, 2}, reverse=True):
            if 1 < n <= len(top): ps.update(dict.fromkeys(s.count(top[:n], 80)))
        V = s.vec(); qv = s.qvec(q) if V else None; NV = int(os.environ.get("NVEC", 40))
        if qv is not None and NV: ps.update(dict.fromkeys(p for p, _ in V.near(qv, NV)))        # the second way in: passages near in meaning
        LIVE = bool(os.environ.get("LIVE")); fa = s.focus(terms); LEARN = (bool(os.environ.get("LEARN")) or LIVE) and not raw
        s._aq = None; s.assoc(q)
        if os.environ.get("NAMES") or LIVE: fa = s.byname(q)
        if LEARN:                                           # the cards are read by what was learned, not by the hand-written tables
            bx = s.learned(q, float(os.environ.get("FLOOR", 0.8)) if floor is None else floor, float(os.environ.get("OWN", 1.0)), LIVE)
            if bx:
                field, key, a, val = bx; p0 = s.c.execute("select p0 from art where id = ?", (a,)).fetchone()[0]; lv = "sure"; wit = None; bel = None
                if LIVE:                                    # the answer is the thing the bond leads to; it is a fact when the bond is believed enough (FACT in kb/graph.py)
                    b, wit, fc, _, bel = s._bond; lv = "sure" if fc else "doubt"
                    if b is not None: key = re.sub(r"\s*\(.*?\)", "", s.c.execute("select title from art where id = ?", (b,)).fetchone()[0])
                return {"key": key, "answer": f"{field}: {val}", "source": s.title(p0), "articles": 1, "conf": bel if LIVE else 0.97, "level": lv, "confirmed": key if lv == "sure" else None, "others": [], "passages": 1,
                        "forms": {key: 1}, "kind": kind, "card": "box:" + field, "witnesses": wit}
        bx = None if raw or LEARN or os.environ.get("NOCARDS") else s.box(q, kind, s._wide[:3], terms)
        if bx:
            field, key, a, val = bx; p0 = s.c.execute("select p0 from art where id = ?", (a,)).fetchone()[0]
            return {"key": key, "answer": f"{field}: {val}", "source": s.title(p0), "articles": 1, "conf": 0.97, "level": "sure", "confirmed": key, "others": [], "passages": 1,
                    "forms": {key: 1}, "kind": kind, "card": "box:" + field}
        cd = None if raw or LEARN or os.environ.get("NOCARDS") else s.card(q, kind, s._wide, terms)
        if cd:
            what, val, a = cd; p0 = s.c.execute("select p0 from art where id = ?", (a,)).fetchone()[0]; lead = (s.sents(p0) or [""])[0]
            if os.environ.get("THINGS") and kind not in ("year", "num"): val = s.thing([a], [stem(w) for w in WORD.findall(val)], np.ones(len(WORD.findall(val))), s.titleindex()[1]) or val
            return {"key": val, "answer": lead, "source": s.title(p0), "articles": 1, "conf": 0.95, "level": "sure", "confirmed": val, "others": [], "passages": 1,
                    "forms": {val: 1}, "kind": kind, "card": what}
        for a in fa:
            p0, n = s.c.execute("select p0, np from art where id = ?", (a,)).fetchone(); ps.update(dict.fromkeys(range(p0, p0 + min(n, 80))))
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
        votes = {}; best = {}; shown = {}; forms = {}; sig = {}; p0s = {a: s.c.execute("select p0 from art where id = ?", (a,)).fetchone()[0] for a in fa}
        idx, tstems, _ = s.titleindex(); fact = T - set().union(*[set(tstems[a]) for a in fa]) if fa else set()
        size = {a: math.log(2 + s.c.execute("select np from art where id = ?", (a,)).fetchone()[0]) for a in fa}       # of namesakes, the long article is the known one
        size = {a: v / max(size.values()) for a, v in size.items()}
        for p in ps:
            art = int(s.P[p, 1]); tst = set(stems(s.title(p))) & T if art in fa else set()
            for snt in s.sents(p):
                words = WORD.findall(snt); st = [stem(w) for w in words]; sst = set(st)
                hit = {t: 1.0 for t in terms if t in sst or t in tst}
                for x in sst & soft.keys() if soft else ():
                    t, c = soft[x]
                    if c > hit.get(t, 0): hit[t] = c
                cov = sum(s.idf(t) * c for t, c in hit.items()) / tot
                if cov < 0.5: continue
                here = {x for x in sst if x in fact or (x in soft and soft[x][0] in fact)}
                said = not fact or bool(here)                               # does the sentence say what is asked, or does it only name the subject?
                pos = [i for i, x in enumerate(st) if x in (here or T)]; w = cov * cov * (1 if said else 0.3)
                for i, (wd, x) in enumerate(zip(words, st)):
                    if x in qs or x in QSTOP or x in soft or len(wd) < 2: continue
                    if kind == "year":
                        if not (wd.isdigit() and 3 <= len(wd) <= 4): continue
                    elif kind == "num":
                        if not wd[0].isdigit(): continue
                    elif kind in ("name", "place"):
                        if not wd[0].isupper() or len(wd) < 3 or s.df(x) > (0.001 if i == 0 else 0.02) * s.np: continue   # the first word of a sentence is a name only when it is rare
                        if re.search(r"(ович|евич|йович|івна|ївна)[а-яіїє]{0,2}$", wd) or x in tst: continue                   # a patronymic or the subject itself is not the answer
                        if kind == "place" and not (i > 0 and words[i - 1].lower() in PLACE or i > 1 and words[i - 2].lower() in PLACE): continue
                    elif len(wd) < 3 or wd[0].isdigit() or s.df(x) > 0.03 * s.np: continue
                    if kind == "num" and (wd[0] == "0" or (i > 0 and words[i - 1].isdigit() and len(wd) == 3)): continue           # a tail of "1 055" is not a number of its own
                    d = min((abs(i - j) for j in pos), default=3)
                    v = w / (1 + d / 4) * (2 if kind == "any" and wd[0].isupper() and i > 0 else 1) * (1 + 3 * s._cov.get(art, 0) * size.get(art, 1) if art in fa else 1)
                    va = votes.setdefault(x, {}); fx = forms.setdefault(x, {}); fx[wd] = fx.get(wd, 0) + 1
                    g = sig.setdefault(x, [0.0, 0.0, 0, 9.0, 0.0, 0.0])        # focus vote, near and said, full sentences, least distance, lead of the focus article, plain vote
                    if art in fa: g[0] = max(g[0], v); g[4] = max(g[4], 1.0 / (1 + p - p0s[art]))
                    if said and d <= 2: g[1] = max(g[1], w)
                    if cov > 0.99: g[2] += 1
                    g[3] = min(g[3], d); g[5] = max(g[5], w / (1 + d / 4))
                    if v > va.get(art, 0): va[art] = v
                    if v > best.get(x, (0,))[0]: best[x] = (v, p, snt); shown[x] = wd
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
        if R is not None:                                   # the learned reader: a few dozen numbers weigh the signs of every candidate
            z = ((F - R["mu"]) / R["sd"]) @ R["w"][kind]; pr = np.exp(z - z.max()); pr /= pr.sum(); o = np.argsort(-pr)
            rk = [keys[i] for i in o]; k = rk[0]; conf = float(pr[o[0]]); sure = R["sure"]; next_ = float(pr[o[1]]) if len(o) > 1 else 0.0
        else:
            rk = keys; k = rk[0]; conf = sc[k] / (sc[k] + (sc[rk[1]] if len(rk) > 1 else 0)); next_ = 1.0 - conf
        thing = s.thing(fa, rk, pr if R is not None else None, tstems) if os.environ.get("THINGS") and kind not in ("year", "num") else None
        # Three levels of knowing. Sure: the vote is clear and two articles or more agree. Doubt: there is a best guess.
        # None: the guess is as good as a coin lost (measured on the lessons: confidence under 0.3 or one article only -> 1 right of 20).
        ok = conf >= sure and len(votes[k]) >= 2; level = "sure" if ok else "none" if conf < s.LOW or len(votes[k]) < 2 else "doubt"
        if thing: shown = dict(shown); shown[k] = thing
        return {"key": shown[k], "answer": best[k][2], "source": s.title(best[k][1]), "articles": len(votes[k]), "conf": conf, "level": level,
                "confirmed": shown[k] if ok else None, "others": [shown[x] for x in rk[1:4]], "passages": len(ps), "forms": forms[k], "kind": kind, "next": next_}
    # Saying it. The question is turned into a statement and the fact is put in. Nothing is generated: the words are
    # the user's own, the fact is the reader's. The fact is given in its dictionary form: of all the forms seen in the
    # store, the one that titles of articles use most (a title stands in the nominative).
    def titlewords(s):                                  # stem -> {first word of a title: in how many titles}
        if not hasattr(s, "_tw"):
            import pickle; f = os.path.join(os.path.dirname(s.c.execute("pragma database_list").fetchone()[2]), "titlefirst.pkl")
            if os.path.exists(f): s._tw = pickle.load(open(f, "rb"))
            else:
                s._tw = {}
                for (t,) in s.c.execute("select title from art"):
                    w = WORD.findall(t)
                    if w: d = s._tw.setdefault(stem(w[0]), {}); d[w[0]] = d.get(w[0], 0) + 1
                pickle.dump(s._tw, open(f, "wb"))
        return s._tw
    def lemma(s, forms):                                # a title begins with its head word in the nominative
        tw = s.titlewords().get(stem(next(iter(forms))), {}); low = {w.lower(): (c, w) for w, c in tw.items()}
        seen = [(low[f.lower()][0], forms[f], f) for f in forms if f.lower() in low]
        if seen and len(forms) > 1: return max(seen)[2]     # a card gives one form only, often not the nominative: then the titles decide
        if tw and max(tw.values()) >= 3:
            top = max(tw.values()); w = min((x for x in tw if tw[x] * 4 >= top), key=lambda x: (len(x), -tw[x]))    # of the common ones, the shortest: the nominative
            return w if next(iter(forms))[0].isupper() else w.lower()
        return max(forms, key=lambda f: (forms[f], -len(f)))
    def say(s, q, r):
        t = q.strip().rstrip("?").strip(); kind = r["kind"]; cap = lambda x: x[:1].upper() + x[1:]
        k = r["key"] if kind in ("year", "num") or str(r.get("card", "")).startswith("box:") else s.lemma(r["forms"])
        if kind == "num":                                   # a number goes with its unit when the source gives one
            m = re.search(re.escape(r["key"]) + r"\s?(%|°\s?[CС]|[а-яіїє]{1,3}\b\.?)", r["answer"]); k = m.group(0) if m else k
        m = re.match(r"(?i)^(?:коли|[ув] якому році|якого року)\s+(.+)$", t)
        if m and kind == "year": return f"{cap(m.group(1))} у {k} році."
        m = re.match(r"(?i)^хто\s+(.+)$", t)
        if m:
            rest = m.group(1); verb = re.match(r"(?i)^(є|був|була|\w+(?:в|ла|ло|ли|вся|лася|лись|ує|ає|ить))\b", rest)
            return f"{k} {rest}." if verb else f"{cap(rest)} — {k}."
        m = re.match(r"(?i)^де\s+(.+)$", t)
        if m and kind == "place": return f"{k} — там {m.group(1)}."
        m = re.match(r"(?i)^скільки\s+(.+)$", t)
        if m and kind == "num": return f"{cap(m.group(1))} — {k}."
        m = re.match(r"(?i)^як(?:а|ий|е|і)\s+(\w+)\s+є\s+(.+)$", t)
        if m: return f"{cap(k)} є {m.group(2)}."
        m = re.match(r"(?i)^як(?:а|ий|е|і)\s+(.+)$", t)
        if m:
            rest = m.group(1).split()
            if len(rest) == 2 and re.search(r"(ий|ій|ша|ще|ші)$", rest[1]): rest = rest[::-1]      # "океан найбільший" -> "найбільший океан"
            return f"{cap(' '.join(rest))} — {k}."
        return None
if __name__ == "__main__":
    import time
    kb = KB("data/kb", "data/tok.json")
    for q in sys.argv[1:]:
        t0 = time.time(); r = kb.answer(q); dt = time.time() - t0
        if not r: print(f"? {q}\n  нічого не знайдено"); continue
        print(f"? {q}\n  {r['key']}{'' if r['confirmed'] else '  (не впевнена)'}\n  {r['answer']}\n  [стаття: {r['source']}; голосів від статей: {r['articles']}; впевненість {r['conf']:.2f}; інші варіанти: {', '.join(r['others'])}; {dt*1000:.0f} мс]")
