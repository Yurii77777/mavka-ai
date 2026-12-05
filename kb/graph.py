# graph.py - the living graph. Every fact of the school becomes a bond: thing --concept--> thing (or a number, a year, a word).
#
# Tables in data/kb/graph.sqlite:
#   say     - the log of testimonies. One line: a witness said, at a stage of learning, that a bond holds (sign +1) or does
#             not (sign -1), how reliable this very testimony is (p; empty = the reliability of the witness, table source)
#             and in which way it was said (way: the template of the first sentence, a rule, the reading; may be empty).
#             Nothing is ever changed in place: learning adds lines, a stage can be taken back or switched off as a whole.
#   source  - the witnesses: name, origin, reliability, and how the reliability was found (measured: right of total; or declared).
#   copies  - who copies whom: for every pair of witnesses that speak of the same things, the share of its words that
#             each takes from the other. Measured from the log (depend), never typed in.
#   model   - what the measuring of the copies found by the way: the prior of dependence, the number of false values.
#   edge    - the bonds as the model reads them, computed from the log by kb/belief.py: every value of a thing's concept
#             gets its probability p. A bond is a fact when p >= FACT, otherwise a doubt.
#
# How a bond is believed (the mathematics is in kb/belief.py, read it first):
#   - a testimony weighs ln(p / (1 - p)); the weights of the witnesses add, a testimony against subtracts;
#   - what a witness copied from another witness of the same value is not its own word: its weight counts by the share
#     that is its own (table copies);
#   - a concept holds one value: the values compete, the stronger wins and the belief falls by itself;
#   - a certain witness (p = 1, the teacher) is an observation: what it says holds, what it denies does not.
#
# The witnesses. A witness is a name and a way of saying: card, lead:{{дн}}, lead:(1), text:rule, text:read.
#   card                 - a card of the encyclopedia says it (kb/teach.py). It is read exactly; how often the cards are
#                          right is measured by how often a card and the typed template of the first sentence give the
#                          same year: they agree only when both origins are right (accuracy).
#   lead:TEMPLATE        - the first sentence says it in a typed template: "{{ДН|27|8|1856}}" (kb/leads.py), or as the
#                          first date in the brackets, "(1)"; a date in the brackets next to a typed template of the
#                          same concept is a way of its own, "(1) by a template". Every way is measured apart, against
#                          the cards. A way that is right less than half the time speaks against what it says.
#   text:rule, text:read - a rule of the first school or a pattern of the school of reading read it from the text
#                          (kb/fill.py, kb/read.py). Every line carries the reliability of its own rule or pattern.
#   title                - the title says it in brackets: "Чорна рада (фільм)"; only for the marks below.
#   teacher              - certain: the teacher's typed word (kb/teacher.tsv).
#   experience           - the teacher's verdict on an answer of the model (kb/exp.py). "Right" is certain: the bond gave the
#                          teacher's own answer. "Wrong" is evidence against the bond, as strong as it was measured: a true
#                          bond too gives an answer judged wrong, when the question asked another thing (see verdicts()).
#
# Who copies whom (depend). Two readers of one sentence make the same mistake; a source that rewrites the encyclopedia
# repeats it. Such witnesses must not be counted twice, and how much they repeat each other is measured, not told:
# two witnesses that often share a value the others hold false copy; two that only share true values may not; two that
# differ do not (Dong, Berti-Equille, Srivastava, PVLDB 2009; the mathematics is in kb/belief.py, point 6).
# The origin of a witness (table source) is what is known before any measuring: pairs of one origin are expected to
# copy more than pairs of different origins, and how much more is learned from the pairs themselves. A pair that was
# never seen together is taken to copy as much as that expectation says.
#
# Two layers (accuracy, precise, whose; the mathematics is in kb/belief.py, point 7; docs/kbt.md). A witness reads an
# origin: the cards, the texts of the articles, a poured source. "The witness misread its origin" and "the origin is
# wrong" are two different mistakes (Dong et al., Knowledge-Based Trust, PVLDB 2015). First the witnesses of one
# origin tell what the origin says; then the origins, each as accurate as it was measured (table origin), tell what
# is true. Many readers of one text make sure of what the text says, not that the text is right. The precision and
# the recall of every extractor are kept concept by concept (table extractor, the command extractors).
#
# A new source of knowledge (another encyclopedia, a database, a file of your own) is poured the same way:
#   graph.py ... source NAME ORIGIN      name it; ORIGIN is NAME for a source of its own, or the origin it is made from
#   graph.py ... pour NAME FILE          a typed file: thing, concept, value, + or -   -> the stage NAME:FILE
#   The source is then weighed by itself: how often it agrees with the cards where both speak, and how much it copies
#   from every witness it meets. Until it was checked at least once it weighs nothing (reliability 0.5).
#   "source NAME ORIGIN P" declares the reliability instead (1 = certain).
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
#        python3 -I kb/graph.py data/kb data/tok.json depend                  measure who copies whom, compute every bond anew
#        python3 -I kb/graph.py data/kb data/tok.json copies                  who copies whom, as it was measured
#        python3 -I kb/graph.py data/kb data/tok.json check                   are the beliefs honest? three ways of adding the witnesses against the cards
#        python3 -I kb/graph.py data/kb data/tok.json origins                 measure how often an origin (the cards, the texts) is right in what it says
#        python3 -I kb/graph.py data/kb data/tok.json extractors [measure | CONCEPT]   the precision and the recall of every extractor, concept by concept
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
ROUNDS = 20; STILL = 0.005                           # the copies are measured in rounds, until no share moves by more than STILL
# The witnesses that are certain by their nature. Everything else is measured: see build() and weigh().
DECLARED = (("teacher", "teacher", B.CERTAIN, "declared: the teacher's typed word is an observation, not evidence"),
            ("experience", "experience", B.CERTAIN, "declared: the answer by the bond was the teacher's own answer; a verdict against is measured, see verdicts()"),
            ("title", "title", None, "only for the marks, which are not judged"))
def opened(d):
    g = sqlite3.connect(d + "/graph.sqlite")
    g.executescript("""create table if not exists say(src integer, concept text, obj text, key text, val text, who text, stage text, sign integer, p real, way text);
        create index if not exists say_stage on say(stage); create index if not exists say_src on say(src);
        create table if not exists edge(src integer, concept text, dst integer, key text, val text, n integer, who text, fact integer, p real);
        create index if not exists edge_src on edge(src);
        create table if not exists source(who text primary key, origin text, p real, right integer, total integer, how text, q real);
        create table if not exists copies(a text, b text, seen integer, dep real, ab real, ba real, primary key (a, b));
        create table if not exists model(name text primary key, value real);
        create table if not exists origin(name text primary key, a real, checked text, how text);
        create table if not exists extractor(who text, concept text, said integer, right integer, found integer, primary key (who, concept));
        create table if not exists stageoff(name text primary key);
        create table if not exists many(concept text primary key);""")
    for t in ("say", "edge"):                        # a graph of before the mathematics: the same log, one column more
        if "p" not in [r[1] for r in g.execute(f"pragma table_info({t})")]: g.execute(f"alter table {t} add column p real")
    if "q" not in [r[1] for r in g.execute("pragma table_info(source)")]: g.execute("alter table source add column q real")
    if "way" not in [r[1] for r in g.execute("pragma table_info(say)")]:          # a log of before the ways: the text spoke in two ways, by the stage; the first sentences get theirs when the school is built again
        g.execute("alter table say add column way text"); g.execute("update say set way = case stage when 'read' then 'read' else 'rule' end where who = 'text' and stage in ('read', 'school')")
    g.executemany("insert or ignore into source(who, origin, p, how) values (?, ?, ?, ?)", DECLARED); g.commit()
    return g
def templates(c):                                    # what the typed templates of the first sentences give -> {(article, concept): the template's value}
    of = {}; book = os.path.join(os.path.dirname(os.path.abspath(__file__)), "textbook.tsv")
    for l in open(book, encoding="utf-8"):
        if l.strip() and not l.startswith("#"):
            p = l.rstrip("\n").split("\t"); of.update({f.strip().lower(): p[0] for f in p[-1].split("|") if f.startswith("{{")})
    try: return {(a, of[field]): val for a, field, val in c.execute("select art, field, val from lead") if field.startswith("{{") and of.get(field)}
    except sqlite3.OperationalError: return {}
def year(val):                                       # the year of a typed date
    m = re.search(r"(?<!\d)(\d{4})(?!\d)", val) or re.search(r"(?<!\d)(\d{3})(?!\d)", val); return m.group(1) if m else None
def obj(dst, key): return "#%d" % dst if dst is not None else re.sub(r"\s+", " ", key).strip().lower()
def thing(o): return int(o[1:]) if re.fullmatch(r"#\d+", o) else None       # the thing a value of the log names, if it names one ("#перелік" is a word)
def measured(g, who, origin, right, total, how):     # a witness that was checked: its reliability is the rate of the checks
    g.execute("insert or replace into source(who, origin, p, right, total, how) values (?, ?, ?, ?, ?, ?)", (who, origin, B.rate(right, total), right, total, how))
class Sources(dict):                                 # witness -> (origin, reliability of its word for, of its word against; empty = the same)
    def __init__(s, g):                              # .of: origin -> (how often it is right in what it says, the origin it was checked against)
        super().__init__((w, (o, p, q)) for w, o, p, q in g.execute("select who, origin, p, q from source"))
        s.of = {n: (a, k) for n, a, k in g.execute("select name, a, checked from origin")}
def sources(g): return Sources(g)
def reliability(S, who, sign, p):                    # of one line of the log: its own, or that of its witness
    if p is not None: return p
    _, p, q = S.get(who, (who, None, None)); return q if sign < 0 and q is not None else p
# The two layers (kb/belief.py, point 7). An origin is what speaks: the cards, the texts of the articles, a poured source.
# A witness is an extractor of its origin. A reliability in the log was measured as "the extractor gives the value of the
# key" (the key of the text is the card, the key of the card is the typed template of the text). Three things must hold
# for that: the extractor read its origin right, the origin is right, the key is right. So the precision of the extractor
# alone is the measured reliability over the accuracies of the two origins. An extractor that comes out exact (the typed
# template, the card itself) is certain of what its origin says - which is not yet the truth.
def precise(S, who, p):                              # the reliability a witness was measured at -> its precision as an extractor
    a, key = S.of.get(S.get(who, (who,))[0], (1.0, None))
    if p is None or key is None or p >= B.CERTAIN: return p
    x = p / (a * S.of.get(key, (1.0,))[0]); return B.CERTAIN if x >= 1.0 else x
def whose(S):                                        # -> the function kb/belief.py asks: witness -> (its origin, the accuracy of the origin)
    memo = {}
    def source(w):
        if w not in memo: o = origin(S, w); memo[w] = (o, S.of.get(o, (1.0,))[0])
        return memo[w]
    return source
def accuracy(g, quiet=True):                         # how often an origin is right in what it says
    # The card and the typed template of the first sentence are read exactly, so where they differ, one of the two
    # origins is wrong: they agree in a_card * a_text. Two origins and one number: which of them errs more cannot be
    # told without a third one, so the misses are shared equally. A poured source of its own origin is weighed against
    # the cards the same way (weigh).
    row = g.execute("select right, total from source where who = 'card'").fetchone()
    if not row or row[1] is None: return
    a = B.rate(row[0], row[1]) ** 0.5; how_ = f"measured: a card and a typed template of the first sentence agree in {row[0]} of {row[1]}; the misses are shared equally by the two origins"
    g.execute("insert or replace into origin values ('card', ?, 'body', ?)", (a, how_)); g.execute("insert or replace into origin values ('body', ?, 'card', ?)", (a, how_)); g.commit()
    if not quiet: print(f"  the origins: a card is right in {a:.4f} of what it says, the text of an article in {a:.4f}")
def verdicts(g):                                     # how much a verdict "the answer was wrong" says against the bond that gave the answer
    # The teacher judges an answer, not a bond. A bond that is true may give an answer judged wrong: the question asked
    # another thing, or the right answer was written in other words. How often? The bonds of the cards are true
    # (table source), so: of the card bonds that gave an answer, the share judged wrong is P(wrong verdict | true bond).
    # A false bond cannot give the teacher's answer, so P(wrong verdict | false bond) = 1, and the verdict weighs
    # ln(1 / P(wrong verdict | true bond)): it speaks against the bond with the reliability 1 / (1 + that share).
    n, k = g.execute("""select count(*), coalesce(sum(bad), 0) from (select max(sign < 0) bad from say e where who = 'experience' and exists
                        (select 1 from say c where c.src = e.src and c.concept = e.concept and c.obj = e.obj and c.who = 'card') group by src, concept, obj)""").fetchone()
    q = 1.0 / (1.0 + B.rate(k, n)); g.execute("update source set q = ?, right = ?, total = ? where who = 'experience'", (q, k, n)); g.commit(); return q, k, n
def witness(who, way): return who + ":" + way if way else who                 # a witness is a name and a way of saying
def origin(S, w): return S.get(w.partition(":")[0], (w.partition(":")[0],))[0]      # what a witness is made from, as table source tells it
def kind(S, a, b): return "one origin" if origin(S, a) == origin(S, b) else "two origins"
def said(S, lines, raw=False):                       # the lines of the log about one concept of one thing -> the testimonies as kb/belief.py takes them (raw: the reliabilities as they were measured)
    out = []
    for o, key, val, who, sign, p, way in lines:
        p = reliability(S, who, sign, p)
        if raw is False: p = precise(S, who, p)
        out.append((o, witness(who, way), 0.5 if p is None else p, sign))            # a witness nobody checked weighs nothing
    return out
def copied(g, S=None):                               # -> the share of its words that a witness copies from another one, as a function for kb/belief.py; None while nothing was measured
    m = dict(g.execute("select name, value from model"))
    if not m: return None
    S = S or sources(g); t = {}
    for a, b, ab, ba in g.execute("select a, b, ab, ba from copies"): t[(a, b)] = ab; t[(b, a)] = ba
    def share(w, w0):
        k = t.get((w, w0))
        if k is None: k = t[(w, w0)] = B.unseen(m.get("alpha of " + kind(S, w, w0), 0.5))      # never seen together: the prior of their kind
        return k
    return share
def facing(T, share, S):                             # the pairs that may copy, in the testimonies about one concept of one thing -> ((a, b), (accuracy of a, of b, pi))
    # Two kinds of pairs. Two extractors of one origin: they may misread it the same way. Two origins: one may repeat the
    # other. An origin speaks by what its extractors make of it: its most believed value, as much as it is believed alone.
    # pi: how much the others believe the value the two share; None: the two say different values
    src = whose(S); by = collections.defaultdict(list)
    for t in T: by[src(t[1])[0]].append(t)
    def pairs(one, left):                            # one: {name: (value, reliability)}; left(a, b): the testimonies of the others
        ws = sorted(one)
        for i, a in enumerate(ws):
            oa, pa = one[a]
            for b in ws[i + 1:]:
                ob, pb = one[b]; pi = None
                if oa == ob:
                    rest = left(a, b); pi = min(0.999, max(0.001, round(B.judge(rest + [(oa, None, 0.5, 1)], True, share, src)[oa], 3))) if rest else 0.5
                yield (a, b), (min(0.999, max(0.001, round(pa, 3))), min(0.999, max(0.001, round(pb, 3))), pi)
    for org, Tw in by.items():
        one = {}
        for o, w, p, sign in Tw:
            if sign > 0 and p < B.CERTAIN: one.setdefault(w, {})[o] = max(p, one.get(w, {}).get(o, 0.0))
        yield from pairs({w: next(iter(v.items())) for w, v in one.items() if len(v) == 1}, lambda a, b: [t for t in T if t[1] != a and t[1] != b])    # an extractor that reads two values is left out
    if len(by) > 1:
        top = {}
        for org, Tw in by.items():
            if any(t[3] < 0 for t in Tw): continue
            P = B.judge(Tw, True, share, src); o = max(P, key=P.get)
            if 0.0 < P[o] < 1.0: top[org] = (o, P[o])
        yield from pairs(top, lambda a, b: [t for t in T if src(t[1])[0] != a and src(t[1])[0] != b])
def lines(g, scope, args):                           # the log by concepts of things: the lines about each
    cur = None; ls = []
    for src, concept, *l in g.execute(f"select src, concept, obj, key, val, who, sign, p, way from say where concept != ? and concept not in (select concept from many) and stage not in (select name from stageoff) {scope} order by src, concept", (IS,) + tuple(args)):
        if (src, concept) != cur:
            if len(ls) > 1: yield cur[1], ls
            cur = (src, concept); ls = []
        ls.append(l)
    if len(ls) > 1: yield cur[1], ls
def things(g, scope, args, S):                       # ... -> the testimonies about each
    for _, ls in lines(g, scope, args): yield said(S, ls)
def depend(g, who=None, half=None, quiet=True):      # who copies whom is measured from the log -> the function of the shares
    # who: only the pairs of this witness, the rest of the table stays (a source was poured). half: only the things of
    # this parity, and nothing is stored (check() measures on one half and checks on the other).
    t0 = time.time(); S = sources(g); m = dict(g.execute("select name, value from model"))
    if who is not None and m:                        # one witness more: its pairs are measured with what is already known
        share = copied(g, S); obs = collections.defaultdict(collections.Counter); mine = lambda w: w.partition(":")[0] == who
        for T in things(g, "and src in (select src from say where who = ?)", (who,), S):
            for pr, k in facing(T, share, S):
                if mine(pr[0]) or mine(pr[1]): obs[pr][k] += 1
        g.execute("delete from copies where a = ? or b = ? or a like ? or b like ?", (who, who, who + ":%", who + ":%"))
        for (a, b), o in obs.items():
            dep, ab, ba, _ = B.copying(B.watched(o, m["false values"]), m.get("alpha of " + kind(S, a, b), 0.5)); g.execute("insert or replace into copies values (?,?,?,?,?,?)", (a, b, sum(o.values()), dep, ab, ba))
        g.commit(); return copied(g, S)
    plain = collections.defaultdict(collections.Counter); hard = []; scope = "" if half is None else f"and src % 2 = {int(half)}"
    for T in things(g, scope, (), S):                # two testimonies: nobody else to ask, the pair is counted once; more: the others are asked again in every round
        if len(T) == 2:
            for pr, k in facing(T, None, S): plain[pr][k] += 1
        else: hard.append(T)
    share = None; old = {}; n = alpha = got = None
    for rnd in range(1, ROUNDS + 1):                 # what the others believe depends on who copies whom, and the other way round: in rounds, as in the paper
        obs = {pr: collections.Counter(o) for pr, o in plain.items()}
        for T in hard:
            for pr, k in facing(T, share, S): obs.setdefault(pr, collections.Counter())[k] += 1
        n, alpha, got = B.dependence({pr: (kind(S, *pr), o) for pr, o in obs.items()})
        far = max((max(abs(v[1] - old.get(pr, (0, 0, 0))[1]), abs(v[2] - old.get(pr, (0, 0, 0))[2])) for pr, v in got.items()), default=0.0); old = got; t = {}
        for (a, b), (dep, ab, ba) in got.items(): t[(a, b)] = ab; t[(b, a)] = ba
        share = (lambda t, alpha: lambda w, w0: t[(w, w0)] if (w, w0) in t else B.unseen(alpha.get(kind(S, w, w0), 0.5)))(t, alpha)
        if not quiet: print(f"  round {rnd}: {len(got)} pairs of witnesses, {n:.0f} false values, the largest move of a share {far:.4f}  [{time.time()-t0:.0f} s]", flush=True)
        if far < STILL: break
    if half is not None: return share
    g.execute("delete from copies"); g.execute("delete from model")
    g.executemany("insert into copies values (?,?,?,?,?,?)", [(a, b, sum(obs[(a, b)].values()), dep, ab, ba) for (a, b), (dep, ab, ba) in got.items()])
    g.executemany("insert into model values (?,?)", [("false values", n), ("rounds", rnd), ("last move", far)] + [("alpha of " + k, a) for k, a in alpha.items()]); g.commit()
    return copied(g, S)
def copies(g):                                       # who copies whom, in words
    m = dict(g.execute("select name, value from model"))
    if not m: print("nothing was measured yet: run depend"); return
    print(f"measured in {m['rounds']:.0f} rounds (the last one moved a share by {m['last move']:.4f}); false values to choose from: {m['false values']:.0f}")
    for k in sorted(x for x in m if x.startswith("alpha of ")): print(f"  the prior that a pair of {k[9:]} is dependent: {m[k]:.3f}; a pair never seen together copies {B.unseen(m[k]):.3f}")
    for a, b, seen, dep, ab, ba in g.execute("select a, b, seen, dep, ab, ba from copies order by max(ab, ba) desc, seen desc"):
        print(f"  {a} ~ {b}: seen together {seen} times; {a} copies {ab:.3f} of its words from {b}, {b} copies {ba:.3f} from {a}")
def check(g):                                        # are the beliefs honest? the copies are measured on one half of the things, the beliefs are checked on the other
    # Where a card speaks and two more witnesses speak, the card is hidden and the others are judged in three ways: in one
    # layer (every witness speaks of the truth itself and is as reliable as it was measured, all independent); in two
    # layers; in two layers with the measured copies. The value believed most is compared with the card. A card is not
    # the truth either: a value believed true at b, one of k named, agrees with the card at a_card * b + (1 - a_card) * (1 - b) / k.
    # An honest belief of 0.9 is right nine times of ten, and the way that is punished least by the logarithmic score
    # (a proper scoring rule: it cannot be gamed) describes the witnesses best.
    S = sources(g); src = whose(S); share = depend(g, half=0, quiet=False); t0 = time.time(); ac = S.of.get("card", (1.0,))[0]; met = lambda b, k: B.trusted(b, ac, k)     # the card too is an origin of the same world: right, it says the true value; wrong, any of the k other states
    ways = (("one layer, all independent", lambda T, R: B.judge(R), lambda b, k: b), ("two layers, the extractors of an origin independent", lambda T, R: B.judge(T, True, None, src), met),
            ("two layers, the measured copies", lambda T, R: B.judge(T, True, share, src), met))
    stat = {w: [0, 0, 0.0, 0.0, collections.defaultdict(lambda: [0, 0, 0.0])] for w, _, _ in ways}
    for _, ls in lines(g, "and src % 2 = 1", ()):
        T = said(S, ls); card = [o for o, w, p, sign in T if w == "card" and sign > 0]; rest = [(t, r) for t, r in zip(T, said(S, ls, True)) if t[1] != "card"]
        if len(card) != 1 or len({t[1] for t, _ in rest if t[3] > 0}) < 2 or any((r[2] >= B.CERTAIN and src(r[1])[1] >= 1.0) or r[3] < 0 for _, r in rest): continue
        for w, f, see in ways:
            P = f([t for t, _ in rest], [r for _, r in rest]); o = max(P, key=P.get); b = min(0.999999, max(1e-6, see(P[o], len(P)))); r = o == card[0]; st = stat[w]
            st[0] += 1; st[1] += r; st[2] += b; st[3] -= np.log(b if r else 1.0 - b); bn = st[4][min(9, int(b * 10))]; bn[0] += 1; bn[1] += r; bn[2] += b
    print(f"the check on the other half: the things where a card and two more witnesses speak; the card is hidden  [{time.time()-t0:.0f} s]")
    for w, _, _ in ways:
        n, k, h, ls, bins = stat[w]
        if not n: print("  nothing to check by"); return
        print(f"  {w}: {n} values; right {k/n:.4f}, the beliefs promised {h/n:.4f}; the logarithmic score {ls/n:.4f} (less is better)")
        for i in sorted(bins): bn = bins[i]; print(f"      believed {i/10:.1f} - {(i+1)/10:.1f}: {bn[0]:7d} values, right {bn[1]/bn[0]:.3f}, promised {bn[2]/bn[0]:.3f}")
def extractors(g, quiet=True):                       # the precision and the recall of every extractor, concept by concept, against the cards
    # precision: of the values it read, the share that the card gives. recall: of the card values that its origin does
    # say (some extractor of the origin read it), the share that this one read. The recall takes no part in the beliefs:
    # it tells how much of what is written the extractor leaves unread.
    S = sources(g); src = whose(S); said_ = collections.Counter(); right = collections.Counter(); found = collections.Counter()
    for f, ls in lines(g, "", ()):
        T = said(S, ls, True); card = {o for o, w, p, sign in T if w == "card" and sign > 0}
        if len(card) != 1: continue
        by = collections.defaultdict(lambda: collections.defaultdict(set))
        for o, w, p, sign in T:
            if w != "card" and sign > 0: by[src(w)[0]][w].add(o)
        for org, ws in by.items():
            for w, v in ws.items(): said_[(w, f)] += 1; right[(w, f)] += bool(card & v)
            found[(org, f)] += any(card & v for v in ws.values())
    g.execute("delete from extractor"); g.executemany("insert into extractor values (?,?,?,?,?)", [(w, f, n, right[(w, f)], found[(src(w)[0], f)]) for (w, f), n in said_.items()]); g.commit()
    if not quiet: told(g)
def told(g, concept=None):                           # the extractors in words
    S = sources(g)
    for n, a, k, how_ in g.execute("select name, a, checked, how from origin order by name"): print(f"the origin «{n}» is right in {a:.4f} of what it says ({how_})")
    print("extractor, concept: precision = right of said (against the card); recall = right of the card values its origin gives")
    for w, f, n, k, fd in g.execute("select who, concept, said, right, found from extractor where (? is null or concept = ?) order by concept, said desc", (concept, concept)):
        if n >= 30: print(f"  {f}, {w}: precision {k/n:.3f} ({k} of {n}); recall {k/max(1, fd):.3f} ({k} of {fd})")
MARKS = """insert into edge select src, concept, null, min(key), min(val), count(distinct case when sign > 0 then who end),
                  group_concat(distinct case when sign > 0 then who end), count(distinct case when sign > 0 then who end) >= 2, null
           from say where SCOPE concept = ? group by src, obj having sum(sign < 0) = 0 and count(distinct case when sign > 0 then who end) > 0"""
PART = 50000                                         # how many things are judged at a time when every bond is computed anew
LINES = "select src, concept, obj, key, val, who, sign, p, way from say where SCOPE concept != ? order by src"
def bonds(g, srcs=None):                             # the bonds are computed from the log: all of them, or those of the things a stage touched
    S = sources(g); many = {c for (c,) in g.execute("select concept from many")}; scope = "stage not in (select name from stageoff) and "; share = copied(g, S)
    if srcs is None: verdicts(g); S = sources(g); g.executescript("drop index if exists edge_src; delete from edge;")
    else:
        g.execute("create temp table if not exists touched(src integer primary key)"); g.execute("delete from touched"); g.executemany("insert or ignore into touched values (?)", [(a,) for a in srcs])
        g.execute("delete from edge where src in (select src from touched)"); scope += "src in (select src from touched) and "
    g.execute(MARKS.replace("SCOPE", scope), (IS,)); out = []; whom = whose(S)
    def close(src, lines):                           # one thing: its concepts one by one
        by = collections.defaultdict(list)
        for l in lines: by[l[0]].append(l[1:])
        for concept, ls in by.items():
            P = B.judge(said(S, ls), concept not in many, share, whom)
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
    g.executemany("insert into say values (?,?,?,?,?,?,?,?,?,?)", [(tuple(r) + (None, None))[:10] for r in rows]); g.commit(); return old | {r[0] for r in rows}
def explain(g, src, concept=None):                   # who said what about a thing -> [(concept, [(value, its words, probability, the extractors, the origins)])]
    # an extractor: (witness, origin, its precision, sign, stage, the share that is its own word); an origin: (origin, how often it is right, how surely it says the value, the share that is its own word)
    S = sources(g); by = collections.defaultdict(list); out = []; many = {c for (c,) in g.execute("select concept from many")}; share = copied(g, S); whom = whose(S)
    for c_, o, key, val, who, sign, p, way, stage in g.execute("select concept, obj, key, val, who, sign, p, way, stage from say where src = ? and concept != ? and stage not in (select name from stageoff)", (src, IS)):
        if concept is None or c_ == concept: by[c_].append((o, key, val, who, sign, p, way, stage))
    for c_, ls in by.items():
        T = said(S, [l[:7] for l in ls]); P = B.judge(T, c_ not in many, share, whom); vals = []; at = collections.defaultdict(list)
        for t in T: at[whom(t[1])].append(t)
        says = {org: B.stated(Tw, c_ not in many, share) for (org, a), Tw in at.items() if a < 1.0}
        for o in sorted(P, key=lambda o: -P[o]):
            mine = [(l, t) for l, t in zip(ls, T) if l[0] == o]; pros = collections.defaultdict(set)
            for l, t in mine:
                if t[3] > 0 and t[2] < B.CERTAIN: pros[whom(t[1])[0]].add(t[1])
            ws = sorted({(t[1], whom(t[1])[0], None if reliability(S, l[3], l[4], l[5]) is None else t[2], t[3], l[7], B.own(t[1], pros[whom(t[1])[0]], share) if share and t[3] > 0 else 1.0) for l, t in mine}, key=lambda w: (-w[3], -(w[2] or 0)))
            for_ = [org for org, c in says.items() if c.get(o, 0.0) > 0.5]
            orgs = sorted((org, a, says[org][o], B.own(org, for_, share) if share and org in for_ else 1.0) for (org, a) in at if a < 1.0 and o in says[org])
            vals.append((o, next(l[1] for l in ls if l[0] == o), P[o], ws, orgs))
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
            stat[card] += 1; rows.append((a, concept, obj(b, key), key, val, "card" if card else "text", "school", 1, p, None if card else "rule"))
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
    # A date in the brackets means one thing in a sentence that has no typed template of the concept, and another thing
    # next to one: there the template holds the date of birth, and the first plain date is the date of death. These are
    # two ways of saying, and each is measured apart. (The measuring of the copies showed it: the first date in the
    # brackets was right in 99 of 100 sentences without a template and in 1 of 300 next to one.)
    typed = set(templates(c))
    for a, field, val in leads:
        concept = of.get(field)
        if not concept or shape.get(concept) != "year": continue
        if field[0] == "(" and owner(a) not in OW.get(concept, ()): continue
        y = year(val)
        if y:
            if field[0] == "(" and (a, concept) in typed: field += " by a template"
            o = obj(None, y); said_.append((len(rows), field)); rows.append((a, concept, o, y, val, "lead", "school", 1, None, field)); nlead += 1
            if (a, concept) in cards: both[field] += 1; agree[field] += cards[(a, concept)] == o
    # The first sentence speaks in several ways: a typed template of a date, or the first date in the brackets. Each way is
    # measured apart, by how often it gives the year of the card, and every line carries the reliability of its way.
    for i, field in said_: rows[i] = rows[i][:8] + (B.rate(agree[field], both[field]), field)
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
    accuracy(g, quiet=False); depend(g, quiet=False); bonds(g); extractors(g); n, k = g.execute("select count(*), sum(fact) from edge where concept != ?", (IS,)).fetchone()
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
    depend(g, who=who); bonds(g, touched)
    for a, b, seen, ab, ba in g.execute("select a, b, seen, ab, ba from copies where a = ? or b = ? order by seen desc", (who, who)):
        me, it, mine, its = (a, b, ab, ba) if a == who else (b, a, ba, ab); print(f"  «{me}» and {it} spoke of the same {seen} times: «{me}» copies {mine:.3f} of its words from {it}")
def teach(d, tokp, path): pour(d, tokp, "teacher", path)
def weigh(g, who, quiet=True):                       # a source is checked against the cards: where both speak of one concept of one thing, do they say the same?
    row = g.execute("select origin, how from source where who = ?", (who,)).fetchone()
    if not row: sys.exit(f"there is no source «{who}»")
    if (row[1] or "").startswith("declared"): sys.exit(f"the reliability of «{who}» is declared, not measured; name the source again without P to measure it")
    n, k = g.execute("select count(*), coalesce(sum(s.obj = c.obj), 0) from say s join say c on c.src = s.src and c.concept = s.concept and c.who = 'card' where s.who = ? and s.sign > 0", (who,)).fetchone()
    measured(g, who, row[0], k, n, "measured: the source and a card say the same of one concept of one thing")
    if row[0] == who:                                # a source of its own origin: a typed file is read exactly, so every miss is the origin's (or the card's); no surer than its checks allow
        ac = g.execute("select a from origin where name = 'card'").fetchone(); a = min(B.rate(k, n) / (ac[0] if ac else 1.0), B.rate(n, n))
        g.execute("insert or replace into origin values (?, ?, 'card', ?)", (who, a, f"measured: the source and a card say the same in {k} of {n}; the card is right in {ac[0] if ac else 1.0:.4f}"))
    g.commit()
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
            for o, key, p, ws, orgs in vals:
                print(f"    {T(o) or key}: {p:.3f} ({'a fact' if p >= FACT else 'a doubt'})")
                for org, a, c, mine in orgs: print(f"        the origin «{org}» says it with {c:.3f}, and is right in {a:.4f} of what it says" + (f"; {mine:.2f} of it is its own word" if mine < 0.9995 else ""))
                for who, org, r, sign, stage, mine in ws:
                    reads = any(o_ == org for o_, *_ in orgs)                    # an extractor of an origin that may be wrong, or a witness of the truth itself
                    how_ = ("reads exactly" if reads else "certain") if r is not None and r >= B.CERTAIN else "not checked, weighs nothing" if r is None else f"{'reads right' if reads else 'right'} in {r:.3f}, weighs {B.weight(r):+.2f}"
                    if mine < 0.9995 and r is not None and r < B.CERTAIN: how_ += f", {mine:.2f} of it is its own word: counts {B.weight(r) * mine:+.2f}"
                    print(f"            {'for' if sign > 0 else 'against'}: {who} (origin {org}, stage {stage}): {how_}")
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
        n = g.execute("delete from say where stage = ?", (arg[0],)).rowcount; g.execute("delete from stageoff where name = ?", (arg[0],))
        left = {witness(w, y) for w, y in g.execute("select distinct who, way from say")}                     # a witness that says nothing any more copies from nobody
        g.executemany("delete from copies where a = ? and b = ?", [(a, b) for a, b in g.execute("select a, b from copies").fetchall() if a not in left or b not in left]); bonds(g, srcs)
        print(f"stage {arg[0]} is taken back: {n} testimonies, the bonds of {len(srcs)} things are computed anew")
    elif cmd == "stages":
        g = opened(d); off = {n for (n,) in g.execute("select name from stageoff")}
        for st, n, k, dn in g.execute("select stage, count(*), count(distinct src), sum(sign < 0) from say group by stage"): print(f"{st}: {n} testimonies about {k} things, {dn} denials" + (" (left out)" if st in off else ""))
    elif cmd == "depend":
        t0 = time.time(); g = opened(d); depend(g, quiet=False); copies(g); bonds(g); n, k = g.execute("select count(*), sum(fact) from edge where concept != ?", (IS,)).fetchone()
        print(f"graph: {n} bonds, {k} of them facts (believed at {FACT} or more) [{time.time()-t0:.0f} s]")
    elif cmd == "copies": copies(opened(d))
    elif cmd == "origins": g = opened(d); accuracy(g, quiet=False)
    elif cmd == "extractors":
        g = opened(d)
        if not g.execute("select 1 from extractor limit 1").fetchone() or (arg and arg[0] == "measure"): extractors(g)
        told(g, arg[0] if arg and arg[0] != "measure" else None)
    elif cmd == "check": check(opened(d))
    elif cmd == "bonds":
        t0 = time.time(); g = opened(d); bonds(g); n, k = g.execute("select count(*), sum(fact) from edge where concept != ?", (IS,)).fetchone()
        print(f"graph: {n} bonds, {k} of them facts (believed at {FACT} or more) [{time.time()-t0:.0f} s]")
    elif cmd == "show": show(d, tokp, arg[0])
    elif cmd == "why": why(d, tokp, arg[0], arg[1] if len(arg) > 1 else None)
    else: sys.exit("build | teach FILE | source NAME ORIGIN [P] | pour NAME FILE | weigh NAME | sources | depend | copies | check | off STAGE | on STAGE | retract STAGE | stages | bonds | show NAME | why TITLE [CONCEPT]")
