# graph.py - the living graph. Every fact of the school becomes a bond: thing --concept--> thing (or a number, a year, a word).
#
# Two tables in data/kb/graph.sqlite:
#   say   - the log of testimonies. One line: who said, at which stage of learning, that a bond holds (or does not).
#           Nothing is ever changed in place: learning adds lines, a stage can be taken back as a whole.
#   edge  - the bonds as the model reads them. Computed from the log: a bond is as strong as the number of
#           different witnesses that stand by it. Two witnesses make a fact, one makes a doubt, a denial of the teacher tears it.
#
# The witnesses:
#   card    - a card of the encyclopedia says it (kb/teach.py)
#   text    - the text of the article says it: the value stands in the text, or a reading rule of the school read it there (kb/fill.py)
#   link    - the article links to the thing (kb/links.py): the people who wrote the article pointed at it
#   lead    - the first sentence of the article says it in a typed template: "{{ДН|27|8|1856}}" (kb/leads.py, named in the textbook)
#   title   - the title of the article says it in brackets: "Чорна рада (фільм)"
#   teacher - the teacher said it (a typed file, see kb/teacher.tsv); the teacher's word alone is a fact
#   experience - the model was told that its answer by this bond was right or wrong (kb/exp.py); it counts after 5 times
#
# The layer of context is made of the same bonds. A thing that shares its name with another thing gets the bonds
# "thing --це--> word": the words by which its own definition and title tell it from its namesakes ("роман", "фільм").
# When a question says a name that several things carry, the other words of the question choose the thing (kb/kb.py, byname).
#
# The stages (each can be built again or taken back; the bonds of the things it touched are computed anew):
#   school        - the facts of the school with their witnesses card, text, link, lead
#   marks         - the bonds "це" of the things that have a namesake: the words of the title's brackets and of the lead paragraph
#   teacher:FILE  - what the teacher said in FILE; the file is the truth of its stage: edit the file and teach it again
#   read          - what the school of reading read from the sentences of the articles (kb/read.py), the witness text
#   exp:NAME      - what the model was told about its own answers (kb/exp.py)
#
# usage: python3 -I kb/graph.py data/kb data/tok.json build              the stages school and marks, from the store
#        python3 -I kb/graph.py data/kb data/tok.json teach kb/teacher.tsv the teacher's stage from a typed file
#        python3 -I kb/graph.py data/kb data/tok.json retract STAGE        take a stage back
#        python3 -I kb/graph.py data/kb data/tok.json stages               the stages and what they hold
#        python3 -I kb/graph.py data/kb data/tok.json show "Чорна рада"    the bonds of the things that carry the name
import sys, os, re, time, sqlite3, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kb import KB
from common import stems
IS = "це"; WHO = ("card", "text", "link", "lead", "title", "teacher"); NP = 8; RIVAL = 0.05; SEEN = 5
def opened(d):
    g = sqlite3.connect(d + "/graph.sqlite")
    g.executescript("""create table if not exists say(src integer, concept text, obj text, key text, val text, who text, stage text, sign integer);
        create index if not exists say_stage on say(stage); create index if not exists say_src on say(src);
        create table if not exists edge(src integer, concept text, dst integer, key text, val text, n integer, who text, fact integer);
        create index if not exists edge_src on edge(src);""")
    return g
def obj(dst, key): return "#%d" % dst if dst is not None else re.sub(r"\s+", " ", key).strip().lower()
# Experience (kb/exp.py) is a witness that needs repeating: one word of feedback changes nothing, OFTEN of them make a testimony.
# So its lines are first added up per bond: a sum of +OFTEN is one testimony for, a sum of -OFTEN is one against, less is silence.
OFTEN = 5
BONDS = """select src, concept, case when obj like '#%' then cast(substr(obj, 2) as integer) end, min(key), min(val),
                  count(distinct case when sign > 0 then who end), group_concat(distinct case when sign > 0 then who end),
                  count(distinct case when sign > 0 then who end) >= 2 or sum(who = 'teacher' and sign > 0) > 0
           from (select src, concept, obj, key, val, who, sign from say where WHERE who != 'experience'
                 union all
                 select src, concept, obj, min(key), min(val), 'experience', case when sum(sign) >= OFTEN then 1 when sum(sign) <= -OFTEN then -1 else 0 end
                 from say where WHERE who = 'experience' group by src, concept, obj)
           group by src, concept, obj having sum(sign < 0) = 0 and count(distinct case when sign > 0 then who end) > 0""".replace("OFTEN", str(OFTEN))
def bonds(g, srcs=None):                             # the bonds are computed from the log: all of them, or those of the things a stage touched
    if srcs is None:
        g.executescript("drop index if exists edge_src; delete from edge;"); g.execute("insert into edge " + BONDS.replace("WHERE", "")); g.execute("create index edge_src on edge(src)")
    else:
        g.execute("create temp table if not exists touched(src integer primary key)"); g.execute("delete from touched"); g.executemany("insert or ignore into touched values (?)", [(a,) for a in srcs])
        g.execute("delete from edge where src in (select src from touched)"); g.execute("insert into edge " + BONDS.replace("WHERE", "src in (select src from touched) and"))
    g.commit()
def restage(g, stage, rows):                         # a stage built again replaces itself; -> the things whose bonds must be computed anew
    old = {a for (a,) in g.execute("select distinct src from say where stage = ?", (stage,))}; g.execute("delete from say where stage = ?", (stage,))
    g.executemany("insert into say values (?,?,?,?,?,?,?,?)", rows); g.commit(); return old | {r[0] for r in rows}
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
    def one(a, items):
        p0, n, _ = art[a]; txt = " ".join(kb.tk.decode(kb.toks(p)) for p in range(p0, p0 + min(n, NP))); digits = re.sub(r"(?<=\d)[\s ](?=\d{3}\b)", "", txt); st = None
        linked = set(int(x) for x in dst[int(off[a]):int(off[a + 1])])
        for concept, val, key, card in items:
            sh = shape.get(concept, "word"); b = None; link = 0
            if sh in ("year", "num"):
                k = re.sub(r"[\s ]", "", key); text = 1 if not card else int(bool(k) and re.search(r"(?<!\d)" + re.escape(k) + r"(?!\d)", digits) is not None)
            else:
                b, link = nm.thing(a, val, key, linked); res[(sh, b is not None)] += 1
                if not card: text = 1
                else:
                    if st is None: st = set(stems(txt))
                    ks = stems(key); text = int(bool(ks) and all(t in st for t in ks))
            o = obj(b, key); stat[(card, text, link)] += 1
            for who, on in (("card", card), ("text", text), ("link", link)):
                if on: rows.append((a, concept, o, key, val, who, "school", 1))
    cur = None; items = []
    for a, concept, val, key, card in c.execute("select art, concept, val, key, 1 from know union all select art, concept, val, val, 0 from fact order by 1").fetchall():
        if a != cur:
            if cur is not None: one(cur, items)
            cur = a; items = []; things += 1
        items.append((concept, val, key, card))
    if cur is not None: one(cur, items)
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
        if m: rows.append((a, concept, obj(None, m.group(1)), m.group(1), val, "lead", "school", 1)); nlead += 1
    touched = restage(g, "school", rows); tot = sum(stat.values()); print(f"  typed values of the first sentences taken as witnesses: {nlead}")
    print(f"stage school: {tot} bonds of {things} things, {len(rows)} testimonies [{time.time()-t0:.0f} s]")
    for sh in ("name", "word"): print(f"  values of the shape '{sh}' that became a thing: {res[(sh, True)]} of {res[(sh, True)] + res[(sh, False)]}")
    for w in (1, 2, 3): print(f"  bonds with {w} witness(es): {sum(v for k, v in stat.items() if sum(k) == w)}")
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
            rows.append((a, IS, t, t, "", "title", "marks", 1)); seen.add(t)
        for t in list(dict.fromkeys(stems(first)))[:40]:
            if t not in ts and len(t) > 2: rows.append((a, IS, t, t, "", "text", "marks", 1))
    touched |= restage(g, "marks", rows); print(f"stage marks: {len(rival)} things have a namesake, {len(rows)} testimonies [{time.time()-t0:.0f} s]")
    bonds(g); print(f"graph: {g.execute('select count(*) from edge').fetchone()[0]} bonds, {g.execute('select count(*) from edge where fact').fetchone()[0]} of them facts [{time.time()-t0:.0f} s]")
def teach(d, tokp, path):                            # the teacher's file is typed; a line that breaks the template stops the lesson
    kb = KB(d, tokp); c = kb.c; g = opened(d); nm = Names(d); shape = dict(c.execute("select name, shape from concept")); rows = []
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
            key = re.sub(r"[\s ]", "", val); o = key
            if not re.fullmatch(r"\d+(?:[.,]\d+)?", key): bad(f"the concept «{concept}» takes a number, found «{val}»")
        else:
            b, _ = nm.thing(a, val, val); key = val; o = obj(b, val)
        rows.append((a, concept, o, key, val, "teacher", "teacher:" + os.path.basename(path), 1 if sg == "+" else -1))
    bonds(g, restage(g, "teacher:" + os.path.basename(path), rows)); print(f"stage teacher:{os.path.basename(path)}: {len(rows)} testimonies ({sum(r[7] < 0 for r in rows)} denials)")
def show(d, tokp, name):
    kb = KB(d, tokp); g = opened(d); nm = Names(d); rows = nm.meant(name); tot = sum(n for _, n in rows) or 1
    for a, n in sorted(rows, key=lambda r: -r[1])[:6]:
        print(f"{kb.c.execute('select title from art where id = ?', (a,)).fetchone()[0]}  (meant {n} times of {tot})")
        for concept, b, key, val, k, who, fact in g.execute("select concept, dst, key, val, n, who, fact from edge where src = ? order by concept = ?, concept", (a, IS)):
            if concept == IS: continue
            to = kb.c.execute("select title from art where id = ?", (b,)).fetchone()[0] if b is not None else key
            print(f"    {concept} -> {to}   [{who}] {'fact' if fact else 'doubt'}")
        print("    " + IS + ": " + ", ".join(f"{k}{'*' if n > 1 else ''}" for k, n in g.execute("select key, n from edge where src = ? and concept = ? order by n desc", (a, IS))))
if __name__ == "__main__":
    d, tokp, cmd = sys.argv[1:4]
    if cmd == "build": build(d, tokp)
    elif cmd == "teach": teach(d, tokp, sys.argv[4])
    elif cmd == "retract":
        g = opened(d); srcs = {a for (a,) in g.execute("select distinct src from say where stage = ?", (sys.argv[4],))}
        if not srcs: sys.exit(f"there is no stage «{sys.argv[4]}»")
        n = g.execute("delete from say where stage = ?", (sys.argv[4],)).rowcount; bonds(g, srcs); print(f"stage {sys.argv[4]} is taken back: {n} testimonies, the bonds of {len(srcs)} things are computed anew")
    elif cmd == "stages":
        for st, n, k, dn in opened(d).execute("select stage, count(*), count(distinct src), sum(sign < 0) from say group by stage"): print(f"{st}: {n} testimonies about {k} things, {dn} denials")
    elif cmd == "show": show(d, tokp, sys.argv[4])
    else: sys.exit("build | teach FILE | retract STAGE | stages | show NAME")
