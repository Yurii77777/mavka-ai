# graph.py - the living graph. Every fact of the school becomes a bond: thing --concept--> thing (or a number, a year, a word).
#
# Tables in data/kb/graph.sqlite:
#   say     - the log of testimonies. One line: a witness said, at a stage of learning, that a bond holds (sign +1) or does
#             not (sign -1), and how reliable this very testimony is (p; empty = the reliability of the witness, table source).
#             Nothing is ever changed in place: learning adds lines, a stage can be taken back or switched off as a whole.
#   source  - the witnesses: name, origin, reliability, and how the reliability was found (measured: right of total; or declared).
#   edge    - the bonds as the model reads them, computed from the log by kb/belief.py: every value of a thing's concept
#             gets its probability p. A bond is a fact when p >= FACT, otherwise a doubt.
#
# How a bond is believed (the mathematics is in kb/belief.py, read it first):
#   - a testimony weighs ln(p / (1 - p)); witnesses of different origins add their weights, a testimony against subtracts;
#   - of the witnesses of one origin only the strongest counts (they read the same words, they are not independent);
#   - a concept holds one value: the values compete, the stronger wins and the belief falls by itself;
#   - a certain witness (p = 1, the teacher) is an observation: what it says holds, what it denies does not.
#
# The witnesses and their origins:
#   card  (origin card)  - a card of the encyclopedia says it (kb/teach.py). Its reliability is measured: how often a card
#                          and the typed template of the first sentence give the same year. A lower bound: they agree only
#                          when both are right.
#   lead  (origin body)  - the first sentence says it in a typed template: "{{ДН|27|8|1856}}" (kb/leads.py). Measured the same way.
#   text  (origin body)  - a rule or a pattern read it from the text (kb/fill.py, kb/read.py). Every line carries the
#                          reliability of its own rule, measured on cards that did not teach it.
#   title (origin title) - the title says it in brackets: "Чорна рада (фільм)"; only for the marks below.
#   teacher              - certain: the teacher's typed word (kb/teacher.tsv).
#   experience           - the teacher's verdict on an answer of the model (kb/exp.py). "Right" is certain: the bond gave the
#                          teacher's own answer. "Wrong" is evidence against the bond, as strong as it was measured: a true
#                          bond too gives an answer judged wrong, when the question asked another thing (see verdicts()).
#
# A new source of knowledge (another encyclopedia, a database, a file of your own) is poured the same way:
#   graph.py ... source NAME ORIGIN      name it; ORIGIN is NAME for an independent source, or the origin it copies from
#   graph.py ... pour NAME FILE          a typed file: thing, concept, value, + or -   -> the stage NAME:FILE
#   The source is then weighed by itself: how often it agrees with the cards where both speak. Until it was checked at
#   least once it weighs nothing (reliability 0.5). "source NAME ORIGIN P" declares the reliability instead (1 = certain).
#
# The layer of context is made of the same log. A thing that shares its name with another thing gets the marks
# "thing --це--> word": the words by which its own definition and title tell it from its namesakes ("роман", "фільм").
# Marks are not judged: a mark is as strong as the number of its witnesses (kb/kb.py, byname).
#
# The stages (each can be built again, switched off and on, or taken back; the bonds it touched are computed anew):
#   school        - the cards, the typed first sentences and the rules of the first school
#   marks         - the marks of the things that have a namesake
#   read          - what the school of reading read from the sentences of the articles (kb/read.py)
#   teacher:FILE  - what the teacher said in FILE; the file is the truth of its stage: edit the file and teach it again
#   NAME:FILE     - what the source NAME said in FILE
#   exp:NAME      - what the model was told about its own answers (kb/exp.py)
#
# usage: python3 -I kb/graph.py data/kb data/tok.json build                 the stages school and marks, from the store
#        python3 -I kb/graph.py data/kb data/tok.json teach kb/teacher.tsv    the teacher's stage from a typed file
#        python3 -I kb/graph.py data/kb data/tok.json source NAME ORIGIN [P]  name a new source
#        python3 -I kb/graph.py data/kb data/tok.json pour NAME FILE          pour a typed file of the source NAME
#        python3 -I kb/graph.py data/kb data/tok.json weigh NAME              measure the source against the cards again
#        python3 -I kb/graph.py data/kb data/tok.json sources                 the witnesses and their reliability
#        python3 -I kb/graph.py data/kb data/tok.json off STAGE | on STAGE    leave a stage out of the bonds, or let it back
#        python3 -I kb/graph.py data/kb data/tok.json retract STAGE           take a stage back for good
#        python3 -I kb/graph.py data/kb data/tok.json stages                  the stages and what they hold
#        python3 -I kb/graph.py data/kb data/tok.json bonds                   compute every bond anew
#        python3 -I kb/graph.py data/kb data/tok.json show "Чорна рада"       the bonds of the things that carry the name
#        python3 -I kb/graph.py data/kb data/tok.json why "Йоганн Себастьян Бах" ["дата народження"]   who said what, and what it weighs
import sys, os, re, time, sqlite3, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kb import KB
from common import stems
import belief as B
IS = "це"; RIVAL = 0.05; SEEN = 5
WHO = ("card", "text", "lead", "title", "teacher", "experience")     # the order in which the witnesses of a bond are named
FACT = 0.95                                          # a bond believed at least so much is said as a fact; below it is a doubt
# The witnesses that are certain by their nature. Everything else is measured: see build() and weigh().
DECLARED = (("teacher", "teacher", B.CERTAIN, "declared: the teacher's typed word is an observation, not evidence"),
            ("experience", "experience", B.CERTAIN, "declared: the answer by the bond was the teacher's own answer; a verdict against is measured, see verdicts()"),
            ("title", "title", None, "only for the marks, which are not judged"))
def opened(d):
    g = sqlite3.connect(d + "/graph.sqlite")
    g.executescript("""create table if not exists say(src integer, concept text, obj text, key text, val text, who text, stage text, sign integer, p real);
        create index if not exists say_stage on say(stage); create index if not exists say_src on say(src);
        create table if not exists edge(src integer, concept text, dst integer, key text, val text, n integer, who text, fact integer, p real);
        create index if not exists edge_src on edge(src);
        create table if not exists source(who text primary key, origin text, p real, right integer, total integer, how text, q real);
        create table if not exists stageoff(name text primary key);
        create table if not exists many(concept text primary key);""")
    for t in ("say", "edge"):                        # a graph of before the mathematics: the same log, one column more
        if "p" not in [r[1] for r in g.execute(f"pragma table_info({t})")]: g.execute(f"alter table {t} add column p real")
    if "q" not in [r[1] for r in g.execute("pragma table_info(source)")]: g.execute("alter table source add column q real")
    g.executemany("insert or ignore into source(who, origin, p, how) values (?, ?, ?, ?)", DECLARED); g.commit()
    return g
def obj(dst, key): return "#%d" % dst if dst is not None else re.sub(r"\s+", " ", key).strip().lower()
def thing(o): return int(o[1:]) if re.fullmatch(r"#\d+", o) else None       # the thing a value of the log names, if it names one ("#перелік" is a word)
def measured(g, who, origin, right, total, how):     # a witness that was checked: its reliability is the rate of the checks
    g.execute("insert or replace into source(who, origin, p, right, total, how) values (?, ?, ?, ?, ?, ?)", (who, origin, B.rate(right, total), right, total, how))
def sources(g): return {w: (o, p, q) for w, o, p, q in g.execute("select who, origin, p, q from source")}     # witness -> (origin, reliability of its word for, of its word against; empty = the same)
def reliability(S, who, sign, p):                    # of one line of the log: its own, or that of its witness
    if p is not None: return p
    _, p, q = S.get(who, (who, None, None)); return q if sign < 0 and q is not None else p
def verdicts(g):                                     # how much a verdict "the answer was wrong" says against the bond that gave the answer
    # The teacher judges an answer, not a bond. A bond that is true may give an answer judged wrong: the question asked
    # another thing, or the right answer was written in other words. How often? The bonds of the cards are true
    # (table source), so: of the card bonds that gave an answer, the share judged wrong is P(wrong verdict | true bond).
    # A false bond cannot give the teacher's answer, so P(wrong verdict | false bond) = 1, and the verdict weighs
    # ln(1 / P(wrong verdict | true bond)): it speaks against the bond with the reliability 1 / (1 + that share).
    n, k = g.execute("""select count(*), coalesce(sum(bad), 0) from (select max(sign < 0) bad from say e where who = 'experience' and exists
                        (select 1 from say c where c.src = e.src and c.concept = e.concept and c.obj = e.obj and c.who = 'card') group by src, concept, obj)""").fetchone()
    q = 1.0 / (1.0 + B.rate(k, n)); g.execute("update source set q = ?, right = ?, total = ? where who = 'experience'", (q, k, n)); g.commit(); return q, k, n
def said(S, lines):                                  # the lines of the log about one concept of one thing -> the testimonies as kb/belief.py takes them
    out = []
    for o, key, val, who, sign, p in lines:
        p = reliability(S, who, sign, p)
        out.append((o, S.get(who, (who,))[0], 0.5 if p is None else p, sign))       # a witness nobody checked weighs nothing
    return out
MARKS = """insert into edge select src, concept, null, min(key), min(val), count(distinct case when sign > 0 then who end),
                  group_concat(distinct case when sign > 0 then who end), count(distinct case when sign > 0 then who end) >= 2, null
           from say where SCOPE concept = ? group by src, obj having sum(sign < 0) = 0 and count(distinct case when sign > 0 then who end) > 0"""
PART = 50000                                         # how many things are judged at a time when every bond is computed anew
LINES = "select src, concept, obj, key, val, who, sign, p from say where SCOPE concept != ? order by src"
def bonds(g, srcs=None):                             # the bonds are computed from the log: all of them, or those of the things a stage touched
    S = sources(g); many = {c for (c,) in g.execute("select concept from many")}; scope = "stage not in (select name from stageoff) and "
    if srcs is None: verdicts(g); S = sources(g); g.executescript("drop index if exists edge_src; delete from edge;")
    else:
        g.execute("create temp table if not exists touched(src integer primary key)"); g.execute("delete from touched"); g.executemany("insert or ignore into touched values (?)", [(a,) for a in srcs])
        g.execute("delete from edge where src in (select src from touched)"); scope += "src in (select src from touched) and "
    g.execute(MARKS.replace("SCOPE", scope), (IS,)); out = []
    def close(src, lines):                           # one thing: its concepts one by one
        by = collections.defaultdict(list)
        for l in lines: by[l[0]].append(l[1:])
        for concept, ls in by.items():
            P = B.judge(said(S, ls), concept not in many)
            for o, p in P.items():
                pro = [l for l in ls if l[0] == o and l[4] > 0]
                if not pro or p <= 0.0: continue     # nobody stands by it, or a certain witness denied it
                ws = {l[3] for l in pro}; who = [w for w in WHO if w in ws] + sorted(ws - set(WHO))
                out.append((src, concept, thing(o), min(l[1] for l in pro), min(l[2] for l in pro), len({S.get(w, (w,))[0] for w in ws}), ",".join(who), int(p >= FACT), p))
    def some(rows):                                  # the lines of some things, in the order of the things
        cur = None; lines = []
        for src, *l in rows:
            if src != cur:
                if cur is not None: close(cur, lines)
                cur = src; lines = []
            lines.append(l)
        if cur is not None: close(cur, lines)
        g.executemany("insert into edge values (?,?,?,?,?,?,?,?,?)", out); out.clear()
    if srcs is not None: some(g.execute(LINES.replace("SCOPE", scope), (IS,)).fetchall())
    else:                                            # the whole log: by parts, so that it never stands in the memory at once
        lo, hi = g.execute("select min(src), max(src) from say").fetchone()
        for a in range(lo or 0, (hi or 0) + 1, PART): some(g.execute(LINES.replace("SCOPE", scope + "src >= ? and src < ? and "), (a, a + PART, IS)).fetchall())
        g.execute("create index edge_src on edge(src)")
    g.commit()
def restage(g, stage, rows):                         # a stage built again replaces itself; -> the things whose bonds must be computed anew
    old = {a for (a,) in g.execute("select distinct src from say where stage = ?", (stage,))}; g.execute("delete from say where stage = ?", (stage,))
    g.executemany("insert into say values (?,?,?,?,?,?,?,?,?)", [r if len(r) == 9 else tuple(r) + (None,) for r in rows]); g.commit(); return old | {r[0] for r in rows}
def explain(g, src, concept=None):                   # who said what about a thing -> [(concept, [(value, its words, probability, [(witness, origin, reliability, sign, stage)])])]
    S = sources(g); by = collections.defaultdict(list); out = []; many = {c for (c,) in g.execute("select concept from many")}
    for c_, o, key, val, who, sign, p, stage in g.execute("select concept, obj, key, val, who, sign, p, stage from say where src = ? and concept != ? and stage not in (select name from stageoff)", (src, IS)):
        if concept is None or c_ == concept: by[c_].append((o, key, val, who, sign, p, stage))
    for c_, ls in by.items():
        P = B.judge(said(S, [l[:6] for l in ls]), c_ not in many); vals = []
        for o in sorted(P, key=lambda o: -P[o]):
            ws = sorted({(l[3], S.get(l[3], (l[3],))[0], reliability(S, l[3], l[4], l[5]), l[4], l[6]) for l in ls if l[0] == o}, key=lambda w: (-w[3], -(w[2] or 0)))
            vals.append((o, next(l[1] for l in ls if l[0] == o), P[o], ws))
        out.append((c_, vals))
    return out
class Names:
    def __init__(s, d): s.c = sqlite3.connect(d + "/links/names.sqlite"); s.m = {}
    def meant(s, words):                             # the things people mean by these words, with how many times
        w = re.sub(r"\s+", " ", words).strip().lower()
        if w not in s.m:
            if len(s.m) > 400000: s.m.clear()
            s.m[w] = s.c.execute("select art, n from name where name = ?", (w,)).fetchall()
        return s.m[w]
    def thing(s, src, val, key, linked=()):          # -> (the thing, does the article link to it)
        for w in dict.fromkeys((key, val)):
            rows = s.meant(w)
            if not rows: continue
            near = [(n, a) for a, n in rows if a in linked and a != src]
            if near: return max(near)[1], 1                                       # of the things so named, the one the article itself points at
            tot = sum(n for _, n in rows); n, a = max((n, a) for a, n in rows)
            if a != src and n >= 0.5 * tot and tot >= 3: return a, 0               # or the one that most people mean
        return None, 0
def build(d, tokp):
    t0 = time.time(); kb = KB(d, tokp); c = kb.c; g = opened(d); nm = Names(d)
    off = np.fromfile(d + "/links/off.i64", np.int64); dst = np.memmap(d + "/links/dst.i32", dtype=np.int32, mode="r")
    shape = dict(c.execute("select name, shape from concept")); art = {a: (p0, n, t) for a, p0, n, t in c.execute("select id, p0, np, title from art")}
    rows = []; stat = collections.Counter(); res = collections.Counter(); things = 0
    # A card speaks with the reliability of the cards (table source). A fact that the first school read from the text
    # (kb/fill.py) speaks with the reliability of its rule: right in prec of the n cards that checked it.
    # That the value of a card also stands somewhere in the text is no witness: it shows that the value belongs to the
    # article, not that it is the value of this concept, and what it weighs cannot be measured without the truth.
    rn = {}
    for f, pr, n in c.execute("select concept, prec, n from rule"): rn[(f, round(pr, 6))] = min(n, rn.get((f, round(pr, 6)), n))
    def one(a, items):
        linked = None
        for concept, val, key, card, prec in items:
            sh = shape.get(concept, "word"); b = None
            if sh not in ("year", "num"):
                if linked is None: linked = set(int(x) for x in dst[int(off[a]):int(off[a + 1])])
                b, _ = nm.thing(a, val, key, linked); res[(sh, b is not None)] += 1
            if card: p = None
            else: n = rn.get((concept, round(prec, 6)), 0); p = B.rate(prec * n, n)
            stat[card] += 1; rows.append((a, concept, obj(b, key), key, val, "card" if card else "text", "school", 1, p))
    cur = None; items = []
    for a, concept, val, key, card, prec in c.execute("select art, concept, val, key, 1, null from know union all select art, concept, val, val, 0, prec from fact order by 1").fetchall():
        if a != cur:
            if cur is not None: one(cur, items)
            cur = a; items = []; things += 1
        items.append((concept, val, key, card, prec))
    if cur is not None: one(cur, items)
    cards = {(r[0], r[1]): r[2] for r in rows if r[5] == "card"}; both = collections.Counter(); agree = collections.Counter(); said_ = []
    # the first sentences: a typed template is a witness of its own; the textbook says which concept a template speaks for
    of = {}; book = os.path.join(os.path.dirname(os.path.abspath(__file__)), "textbook.tsv"); nlead = 0
    for l in open(book, encoding="utf-8"):
        if l.strip() and not l.startswith("#"):
            p = l.rstrip("\n").split("\t"); of.update({f.strip().lower(): p[0] for f in p[-1].split("|") if f.startswith("{{") or f in ("(1)", "(2)")})
    try: leads = c.execute("select art, field, val from lead").fetchall()
    except sqlite3.OperationalError: leads = []
    # a place in the brackets is believed only for a thing whose owner has the concept; the owner is told as the school tells it
    # (kb/fill.py): by the concepts of the card, or by the words of the first sentence
    from teach import guess, ownerof
    from common import stem, WORD
    OW = {}; kw = {}; whose = {}
    for c_, o in c.execute("select concept, owner from owner"): OW.setdefault(c_, []).append(o)
    for x, o, lp in c.execute("select stem, owner, lp from kindword"): kw.setdefault(x, {})[o] = lp
    prior = dict(c.execute("select owner, lp from kindprior")); tst = kb.titleindex()[1]
    def owner(a):
        if a not in whose:
            mine = [f for f, in c.execute("select concept from know where art = ?", (a,)) if f in OW]; who = ownerof(mine, OW) if mine else None
            if who is None:
                p0 = c.execute("select p0 from art where id = ?", (a,)).fetchone()[0]; x = (kb.sents(p0) or [""])[0]
                o, pr = guess(set([stem(y) for y in WORD.findall(x)][:40]) - set(tst[a]), kw, prior); who = o if pr >= 0.8 else ""
            whose[a] = who
        return whose[a]
    for a, field, val in leads:
        concept = of.get(field)
        if not concept or shape.get(concept) != "year": continue
        if field[0] == "(" and owner(a) not in OW.get(concept, ()): continue
        m = re.search(r"(?<!\d)(\d{4})(?!\d)", val) or re.search(r"(?<!\d)(\d{3})(?!\d)", val)
        if m:
            o = obj(None, m.group(1)); said_.append((len(rows), field)); rows.append((a, concept, o, m.group(1), val, "lead", "school", 1, None)); nlead += 1
            if (a, concept) in cards: both[field] += 1; agree[field] += cards[(a, concept)] == o
    # The first sentence speaks in several ways: a typed template of a date, or the first date in the brackets. Each way is
    # measured apart, by how often it gives the year of the card, and every line carries the reliability of its way.
    for i, field in said_: rows[i] = rows[i][:8] + (B.rate(agree[field], both[field]),)
    # The card is measured by the most exact witness there is, the typed templates. A card and a template are two origins
    # and agree only when both are right, so the rate of their agreement is a lower bound of the reliability of a card.
    typed = [f for f in both if f.startswith("{{")]; k = sum(agree[f] for f in typed); n = sum(both[f] for f in typed)
    measured(g, "card", "card", k, n, "measured: a card and a typed template of the first sentence give the same year")
    g.execute("insert or replace into source(who, origin, how) values ('lead', 'body', 'every line carries the reliability of its way of saying, measured against the cards')")
    g.execute("insert or replace into source(who, origin, how) values ('text', 'body', 'every line carries the reliability of its own rule or pattern')")
    touched = restage(g, "school", rows); print(f"  typed values of the first sentences taken as witnesses: {nlead}")
    print(f"stage school: {things} things, {len(rows)} testimonies ({stat[1]} of cards, {stat[0]} read by the rules of the first school) [{time.time()-t0:.0f} s]")
    for sh in ("name", "word"): print(f"  values of the shape '{sh}' that became a thing: {res[(sh, True)]} of {res[(sh, True)] + res[(sh, False)]}")
    print(f"  a card and a typed template agree in {k} of {n}: the reliability of a card is {B.rate(k, n):.3f}")
    for f in sorted(both, key=lambda f: -both[f]): print(f"    the first sentence, {f}: the year of the card in {agree[f]} of {both[f]}, reliability {B.rate(agree[f], both[f]):.3f}")
    # the marks: a thing that shares a name with another thing is told from it by the words of its own definition and title
    rival = set(); cur = None; grp = []
    def close():
        tot = sum(n for _, n in grp)
        if tot >= SEEN:
            big = [a for a, n in grp if n >= RIVAL * tot]
            if len(big) > 1: rival.update(big)
    for name, a, n in nm.c.execute("select name, art, n from name order by name"):
        if name != cur: close(); cur = name; grp = []
        grp.append((a, n))
    close(); rows = []
    for a in rival:
        p0, n, title = art[a]; ts = set(stems(re.sub(r"\(.*?\)", "", title))); first = " ".join(kb.sents(p0))               # the lead paragraph is the definition (a sentence may be cut at a full stop inside a title)
        inb = set(stems(" ".join(re.findall(r"\((.*?)\)", title)))); seen = set()
        for t in inb:
            rows.append((a, IS, t, t, "", "title", "marks", 1, None)); seen.add(t)
        for t in list(dict.fromkeys(stems(first)))[:40]:
            if t not in ts and len(t) > 2: rows.append((a, IS, t, t, "", "text", "marks", 1, None))
    touched |= restage(g, "marks", rows); print(f"stage marks: {len(rival)} things have a namesake, {len(rows)} testimonies [{time.time()-t0:.0f} s]")
    bonds(g); n, k = g.execute("select count(*), sum(fact) from edge where concept != ?", (IS,)).fetchone()
    print(f"graph: {n} bonds, {k} of them facts (believed at {FACT} or more) [{time.time()-t0:.0f} s]")
def pour(d, tokp, who, path):                        # a typed file of a source; a line that breaks the template stops the lesson
    kb = KB(d, tokp); c = kb.c; g = opened(d); nm = Names(d); shape = dict(c.execute("select name, shape from concept")); rows = []; stage = who + ":" + os.path.basename(path)
    src = g.execute("select origin, p, how from source where who = ?", (who,)).fetchone()
    if not src: sys.exit(f"there is no source «{who}»: name it first (source {who} ORIGIN)")
    for n, l in enumerate(open(path, encoding="utf-8"), 1):
        if not l.strip() or l.startswith("#"): continue
        p = [x.strip() for x in l.rstrip("\n").split("\t")]; bad = lambda why: sys.exit(f"{path}, line {n}: {why}\n  {l.rstrip()}")
        if len(p) != 4: bad(f"4 columns are needed (thing, concept, value, + or -), {len(p)} found")
        title, concept, val, sg = p; r = c.execute("select id from art where title = ?", (title,)).fetchone()
        if not r: bad(f"there is no thing with the title «{title}» (the title must be exact)")
        if concept != IS and concept not in shape: bad(f"the concept «{concept}» is not in the textbook (kb/textbook.tsv) and is not «{IS}»")
        if sg not in ("+", "-"): bad(f"the last column is «+» (it is so) or «-» (it is not so), found «{sg}»")
        if not val: bad("the value is empty")
        a = r[0]
        if concept == IS:
            st = stems(val)
            if len(st) != 1: bad(f"a mark is one word, found «{val}»")
            o = st[0]; key = st[0]
        elif shape[concept] in ("year", "num"):
            key = re.sub(r"[\s ]", "", val); o = key
            if not re.fullmatch(r"\d+(?:[.,]\d+)?", key): bad(f"the concept «{concept}» takes a number, found «{val}»")
        else:
            b, _ = nm.thing(a, val, val); key = val; o = obj(b, val)
        rows.append((a, concept, o, key, val, who, stage, 1 if sg == "+" else -1, None))
    touched = restage(g, stage, rows); print(f"stage {stage}: {len(rows)} testimonies ({sum(r[7] < 0 for r in rows)} denials)")
    if not (src[2] or "").startswith("declared"): weigh(g, who, quiet=False)
    bonds(g, touched)
def teach(d, tokp, path): pour(d, tokp, "teacher", path)
def weigh(g, who, quiet=True):                       # a source is checked against the cards: where both speak of one concept of one thing, do they say the same?
    row = g.execute("select origin, how from source where who = ?", (who,)).fetchone()
    if not row: sys.exit(f"there is no source «{who}»")
    if (row[1] or "").startswith("declared"): sys.exit(f"the reliability of «{who}» is declared, not measured; name the source again without P to measure it")
    n, k = g.execute("select count(*), coalesce(sum(s.obj = c.obj), 0) from say s join say c on c.src = s.src and c.concept = s.concept and c.who = 'card' where s.who = ? and s.sign > 0", (who,)).fetchone()
    measured(g, who, row[0], k, n, "measured: the source and a card say the same of one concept of one thing"); g.commit()
    if not quiet: print(f"  the source «{who}» agrees with the cards in {k} of {n}: its reliability is {B.rate(k, n):.3f}" + ("" if n else " - nothing to check it by, it weighs nothing yet"))
    return {a for (a,) in g.execute("select distinct src from say where who = ?", (who,))}
def show(d, tokp, name):
    kb = KB(d, tokp); g = opened(d); nm = Names(d); rows = nm.meant(name); tot = sum(n for _, n in rows) or 1
    for a, n in sorted(rows, key=lambda r: -r[1])[:6]:
        print(f"{kb.c.execute('select title from art where id = ?', (a,)).fetchone()[0]}  (meant {n} times of {tot})")
        for concept, b, key, val, who, fact, p in g.execute("select concept, dst, key, val, who, fact, p from edge where src = ? and concept != ? order by concept, p desc", (a, IS)):
            to = kb.c.execute("select title from art where id = ?", (b,)).fetchone()[0] if b is not None else key
            print(f"    {concept} -> {to}   [{who}] {'fact' if fact else 'doubt'} {p:.3f}")
        print("    " + IS + ": " + ", ".join(f"{k}{'*' if n > 1 else ''}" for k, n in g.execute("select key, n from edge where src = ? and concept = ? order by n desc", (a, IS))))
def why(d, tokp, title, concept=None):               # the testimonies about a thing and what each weighs
    kb = KB(d, tokp); g = opened(d); T = lambda o: kb.c.execute("select title from art where id = ?", (thing(o),)).fetchone()[0] if thing(o) is not None else None
    arts = kb.c.execute("select id from art where title = ?", (title,)).fetchall()
    if not arts: sys.exit(f"there is no thing with the title «{title}» (the title must be exact)")
    for (a,) in arts:
        print(title)
        for c_, vals in sorted(explain(g, a, concept)):
            print(f"  {c_}")
            for o, key, p, ws in vals:
                print(f"    {T(o) or key}: {p:.3f} ({'a fact' if p >= FACT else 'a doubt'})")
                for who, origin, r, sign, stage in ws:
                    how_ = "certain" if r is not None and r >= B.CERTAIN else "not checked, weighs nothing" if r is None else f"right in {r:.3f}, weighs {B.weight(r):+.2f}"
                    print(f"        {'for' if sign > 0 else 'against'}: {who} (origin {origin}, stage {stage}): {how_}")
if __name__ == "__main__":
    d, tokp, cmd = sys.argv[1:4]; arg = sys.argv[4:]
    if cmd == "build": build(d, tokp)
    elif cmd == "teach": teach(d, tokp, arg[0])
    elif cmd == "pour": pour(d, tokp, arg[0], arg[1])
    elif cmd == "source":
        g = opened(d); p = float(arg[2]) if len(arg) > 2 else None
        if p is not None and not 0.5 <= p <= 1.0: sys.exit("a declared reliability lies between 0.5 (weighs nothing) and 1 (certain)")
        g.execute("insert or replace into source(who, origin, p, how) values (?, ?, ?, ?)", (arg[0], arg[1], p, f"declared: {p}" if p is not None else "not checked yet")); g.commit()
        print(f"the source «{arg[0]}» of the origin «{arg[1]}»: " + (f"reliability declared {p}" if p is not None else "it will be weighed against the cards when it is poured"))
    elif cmd == "weigh": g = opened(d); bonds(g, weigh(g, arg[0], quiet=False))
    elif cmd == "sources":
        for who, origin, p, right, total, how_, q in opened(d).execute("select who, origin, p, right, total, how, q from source order by who"):
            print(f"{who} (origin {origin}): " + ("-" if p is None else "certain" if p >= B.CERTAIN else f"{p:.3f}") + (f", against {q:.3f}" if q is not None else "") + (f", {right} of {total}" if total is not None else "") + f"; {how_}")
    elif cmd in ("off", "on"):
        g = opened(d); srcs = {a for (a,) in g.execute("select distinct src from say where stage = ?", (arg[0],))}
        if not srcs: sys.exit(f"there is no stage «{arg[0]}»")
        g.execute("insert or ignore into stageoff values (?)" if cmd == "off" else "delete from stageoff where name = ?", (arg[0],)); g.commit(); bonds(g, srcs)
        print(f"stage {arg[0]} is {'left out' if cmd == 'off' else 'back'}: the bonds of {len(srcs)} things are computed anew")
    elif cmd == "retract":
        g = opened(d); srcs = {a for (a,) in g.execute("select distinct src from say where stage = ?", (arg[0],))}
        if not srcs: sys.exit(f"there is no stage «{arg[0]}»")
        n = g.execute("delete from say where stage = ?", (arg[0],)).rowcount; g.execute("delete from stageoff where name = ?", (arg[0],)); bonds(g, srcs)
        print(f"stage {arg[0]} is taken back: {n} testimonies, the bonds of {len(srcs)} things are computed anew")
    elif cmd == "stages":
        g = opened(d); off = {n for (n,) in g.execute("select name from stageoff")}
        for st, n, k, dn in g.execute("select stage, count(*), count(distinct src), sum(sign < 0) from say group by stage"): print(f"{st}: {n} testimonies about {k} things, {dn} denials" + (" (left out)" if st in off else ""))
    elif cmd == "bonds":
        t0 = time.time(); g = opened(d); bonds(g); n, k = g.execute("select count(*), sum(fact) from edge where concept != ?", (IS,)).fetchone()
        print(f"graph: {n} bonds, {k} of them facts (believed at {FACT} or more) [{time.time()-t0:.0f} s]")
    elif cmd == "show": show(d, tokp, arg[0])
    elif cmd == "why": why(d, tokp, arg[0], arg[1] if len(arg) > 1 else None)
    else: sys.exit("build | teach FILE | source NAME ORIGIN [P] | pour NAME FILE | weigh NAME | sources | off STAGE | on STAGE | retract STAGE | stages | bonds | show NAME | why TITLE [CONCEPT]")
