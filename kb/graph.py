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
#   behind  - the mark of a measuring that is not finished: the weights were measured anew and the bonds were not judged by them yet (settle).
#
# How a bond is believed (the mathematics is in kb/belief.py, read it first):
#   - a testimony weighs ln(p / (1 - p)); the weights of the witnesses add, a testimony against subtracts;
#   - what a witness copied from another witness of the same value is not its own word: its weight counts by the share
#     that is its own (table copies);
#   - a concept holds one value: the values compete, the stronger wins and the belief falls by itself;
#   - a certain witness (p = 1, the teacher) is an observation: what it says holds, what it denies does not.
#
# The witnesses. A witness is a name and a way of saying. The model knows none of them beforehand, but two: every other
# one is declared by an event of the teacher (kb/typed.py, the record "witness"), with the origin it is made of and the
# way it is believed:
#   reference            - the witness the others are measured against (for the encyclopedia: its cards). It is measured
#                          itself by the witnesses that read another origin exactly (their "exact" ways): two exact
#                          readings of two origins agree only when both origins are right (accuracy).
#   measured by its ways - every way of saying is measured apart, by how often it gives the value of the reference.
#                          A way that is right less than half the time speaks against what it says.
#   measured by lines    - every claim carries the reliability of the rule or the pattern that read it.
#   a witness of marks   - it says only the marks below, which are not judged.
#   declared             - the teacher of the source says how reliable it is (1 = certain).
#   measured as a whole  - where the witness and the reference speak of one concept of one thing, do they say the same?
# The two the model has by itself:
#   teacher              - certain: the teacher's own word.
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
# The log is written by two: kb/pour.py writes the events of the template (kb/typed.py) into it, and kb/exp.py writes the
# lines of the witness "experience", one for a bond that a fed lesson judged, under the number of the lesson. A new source
# of knowledge (another encyclopedia, a book, a file of your own) declares its witness and says its claims; it is then
# weighed by itself (settle): how often it agrees with the reference where both speak, and how much it copies from
# every witness it meets. Until it was checked at least once it weighs nothing (reliability 0.5).
# Everything else in the graph is counted from the log and the declarations (settle): the measures of the witnesses and of the
# origins, the copies, the bonds, the report of the extractors. What the log gives no more is not kept: a store poured in
# parts holds what one pour of the same events holds (kb/pour_test.py, step 29).
#
# The layer of context is made of the same log. A thing that shares its name with another thing gets the marks
# "thing --це--> word": the words by which its own definition and title tell it from its namesakes ("роман", "фільм").
# Marks are not judged: a mark is as strong as the number of its witnesses (kb/kb.py, byname).
#
# The stages. Every claim names its stage; a stage can be left out of the bonds and let back as a whole (off, on).
# Then all that a pour measures after its books is measured again, and what was fitted on the bonds goes as after a pour (renew).
# A stage left out is left out of everything that is counted from the log: its lines judge no bond and measure no witness (IN),
# and the store holds the measures and the bonds of a store that never had the stage.
# To take a stage back for good, the events of it are withdrawn (teacher/withdraw.py writes the file, kb/pour.py pours it).
#
# usage: python3 -I kb/graph.py data/kb data/tok.json settle                measure every witness and judge every bond anew
#        python3 -I kb/graph.py data/kb data/tok.json sources                 the witnesses and their reliability
#        python3 -I kb/graph.py data/kb data/tok.json depend                  measure who copies whom, compute every bond anew
#        python3 -I kb/graph.py data/kb data/tok.json copies                  who copies whom, as it was measured
#        python3 -I kb/graph.py data/kb data/tok.json check                   are the beliefs honest? three ways of adding the witnesses against the reference
#        python3 -I kb/graph.py data/kb data/tok.json origins                 measure how often an origin is right in what it says
#        python3 -I kb/graph.py data/kb data/tok.json extractors [measure | CONCEPT]   the precision and the recall of every extractor, concept by concept
#        python3 -I kb/graph.py data/kb data/tok.json off STAGE | on STAGE    leave a stage out of the bonds, or let it back
#        python3 -I kb/graph.py data/kb data/tok.json stages                  the stages and what they hold
#        python3 -I kb/graph.py data/kb data/tok.json bonds                   compute every bond anew
#        python3 -I kb/graph.py data/kb data/tok.json show "Чорна рада"       the bonds of the things that carry the name
#        python3 -I kb/graph.py data/kb data/tok.json why "Йоганн Себастьян Бах" ["дата народження"]   who said what, and what it weighs
import sys, os, re, time, sqlite3, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kb import KB
import belief as B, disk
from typed import IS, OWN
FACT = 0.95                                          # a bond believed at least so much is said as a fact; below it is a doubt
UNCHECKED = "not checked yet"                        # how a witness that is to be measured was measured, before anything was
FITS = ("session.npz", "kinds.json", "session-facts.tsv", "compose.npz")      # what is fitted on the kinds of things: the three files of one fit of kb/session.py, and the reading of nested questions (kb/compose.py), fitted on kinds.json
BESIDE = (".new.", ".old.", ".none.")                # the second names a fit puts beside its files while it puts them in place (kb/choose.py, put)
BONDS = "select distinct concept, src from edge where p >= 0.5 and concept != ?"      # what kinds.json counts of the graph (kb/session.py, kinds): the things that have a bond of a concept
ROUNDS = 20; STILL = 0.005                           # the copies are measured in rounds, until no share moves by more than STILL
# The witnesses the model has by itself, certain by their nature. Every other one is declared by an event and measured: see settle().
# Their names are the template's (kb/typed.py, OWN): the store of the world takes their claims with no declaration, and no event declares them.
DECLARED = ((OWN[0], OWN[0], B.CERTAIN, "declared: the teacher's typed word is an observation, not evidence", "declared"),
            (OWN[1], OWN[1], B.CERTAIN, "declared: the answer by the bond was the teacher's own answer; a verdict against is measured, see verdicts()", "declared"))
def opened(d):
    g = sqlite3.connect(d + "/graph.sqlite")
    g.executescript("""create table if not exists say(src integer, concept text, obj text, key text, val text, who text, stage text, sign integer, p real, way text, eid integer);
        create index if not exists say_stage on say(stage); create index if not exists say_src on say(src); create index if not exists say_eid on say(eid);
        create table if not exists edge(src integer, concept text, dst integer, key text, val text, n integer, who text, fact integer, p real);
        create index if not exists edge_src on edge(src);
        create table if not exists source(who text primary key, origin text, p real, right integer, total integer, how text, q real, mode text);
        create table if not exists exact(who text, way text, primary key (who, way));
        create table if not exists feel(kind text, a text, b text, sign integer, q text, stage text, eid integer); create index if not exists feel_stage on feel(stage); create index if not exists feel_eid on feel(eid);
        create table if not exists told(q text, right text, stage text, eid integer, verdict text); create table if not exists fed(stage text primary key, upto integer);
        create table if not exists copies(a text, b text, seen integer, dep real, ab real, ba real, primary key (a, b));
        create table if not exists model(name text primary key, value real);
        create table if not exists origin(name text primary key, a real, checked text, how text);
        create table if not exists extractor(who text, concept text, said integer, right integer, found integer, primary key (who, concept));
        create table if not exists stageoff(name text primary key);
        create table if not exists many(concept text primary key); create table if not exists behind(what text primary key);
        create table if not exists proof(eid integer, art integer, k integer); create index if not exists proof_art on proof(art); create index if not exists proof_eid on proof(eid);""")
    g.executemany("insert or ignore into source(who, origin, p, how, mode) values (?, ?, ?, ?, ?)", DECLARED); g.commit()
    return g
def lit(x): return "#" + x if re.fullmatch(r"#+\d+", x) else x      # a text of the log that would read as the number of a thing takes one "#" more: "#2" is the thing 2, "##2" is the text "#2"
def obj(dst, key): return "#%d" % dst if dst is not None else lit(re.sub(r"\s+", " ", key).strip().lower())
def thing(o): return int(o[1:]) if re.fullmatch(r"#\d+", o) else None       # the thing a value of the log names, if it names one ("#перелік" is a word)
def measured(g, who, right, total, how):             # a witness that was checked: its reliability is the rate of the checks
    g.execute("update source set p = ?, right = ?, total = ?, how = ? where who = ?", (B.rate(right, total), right, total, how, who))
def ref(g):                                          # the reference: the witness the others are measured against -> (its name, its origin), or None
    return g.execute("select who, origin from source where mode = 'reference'").fetchone()
def named(g):                                        # the order in which the witnesses of a bond are named: as they were declared, the two of the model last
    return [w for w, in g.execute("select who from source order by who in ('teacher', 'experience'), who = 'experience', rowid")]
class Sources(dict):                                 # witness -> (origin, reliability of its word for, of its word against; empty = the same)
    def __init__(s, g):                              # .of: origin -> (how often it is right in what it says, the origin it was checked against)
        super().__init__((w, (o, p, q)) for w, o, p, q in g.execute("select who, origin, p, q from source"))
        s.of = {n: (a, k) for n, a, k in g.execute("select name, a, checked from origin")}
def sources(g): return Sources(g)
def reliability(S, who, sign, p):                    # of one line of the log: its own, or that of its witness
    if p is not None: return p
    _, p, q = S.get(who, (who, None, None)); return q if sign < 0 and q is not None else p
# The two layers (kb/belief.py, point 7). An origin is what speaks: the cards of an encyclopedia, the texts of its articles, a book.
# A witness is an extractor of its origin. A reliability in the log was measured as "the extractor gives the value of the
# key" (the key of an extractor is the reference, the key of the reference is an exact reading of another origin). Three things must hold
# for that: the extractor read its origin right, the origin is right, the key is right. So the precision of the extractor
# alone is the measured reliability over the accuracies of the two origins. An extractor that comes out exact
# is certain of what its origin says - which is not yet the truth.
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
# A line l of a witness beside a line c of the reference, of one concept of one thing. The sign is a part of what a line says: the two are compared
# (MET) where both affirm, or where they speak of one value; they agree (SAME) where they say the same of one value: both affirm it, or both deny it.
# A witness that affirms what the reference denies is a miss. A value the reference only denies says nothing of another value: such a pair is not counted.
# A concept that holds several values at once (table many): a value says nothing of another value there, so the two are compared where they speak of one value only.
# The marks of a thing are several at once too: two witnesses that say the same marks agree in every one of them.
IN = lambda t: f"{t}stage not in (select name from stageoff)"      # a line of the log that counts: its stage is not left out (t: the name of the table in the query, with its point)
BOTH = f"{IN('l.')} and {IN('c.')}"                  # a line and the line of the reference beside it: both count
MET = f"(l.sign > 0 and c.sign > 0 and l.concept != '{IS}' and l.concept not in (select concept from many) or l.obj = c.obj)"; SAME = "(l.obj = c.obj and l.sign = c.sign)"
def ways(g):                                         # the witnesses measured by their ways: every way against the reference -> {(witness, way): (right, of)}
    r = ref(g); out = {}
    for who, in g.execute("select who from source where mode = 'ways'").fetchall():
        st = {w: (0, 0) for w, in g.execute("select distinct way from say where who = ?", (who,))}
        if r: st.update({w: (k, n) for w, n, k in g.execute(f"select l.way, coalesce(sum({MET}), 0), coalesce(sum({SAME}), 0) from say l join say c on c.src = l.src and c.concept = l.concept and c.who = ? where l.who = ? and {BOTH} group by l.way", (r[0], who))})
        g.executemany("update say set p = ? where who = ? and way is ?", [(B.rate(k, n), who, w) for w, (k, n) in st.items()]); out.update({(who, w): v for w, v in st.items()})
    return out
def accuracy(g, quiet=True):                         # the reference is measured, and with it how often an origin is right in what it says
    # The reference and an exact way of another origin are both read exactly, so where they differ, one of the two
    # origins is wrong: they agree in a_reference * a_other. The rate of their agreement is a lower bound of the
    # reliability of the reference. Two origins and one number: which of them errs more cannot be told without a third
    # one, so the misses are shared equally. A poured source of its own origin is weighed against the reference the
    # same way (weigh). An exact way of the origin of the reference itself is no other origin: it reads what the reference
    # reads, and its agreement checks nothing.
    r = ref(g); st = ways(g)
    if not r: g.commit(); return st
    ex = [(w, y) for w, y in g.execute("select who, way from exact where who in (select who from source where origin != ?)", (r[1],)) if (w, y) in st]; k = sum(st[x][0] for x in ex); n = sum(st[x][1] for x in ex)
    measured(g, r[0], k, n, "measured: the reference and an exact way of another origin give the same value"); a = B.rate(k, n) ** 0.5
    other = sorted({o for o, in g.execute("select distinct origin from source where who in (select who from exact)")} - {r[1]})
    how_ = f"measured: the reference and an exact way of another origin agree in {k} of {n}; the misses are shared equally by the two origins"
    if other:
        g.execute("insert or replace into origin values (?, ?, ?, ?)", (r[1], a, other[0], how_))
        for o in other: g.execute("insert or replace into origin values (?, ?, ?, ?)", (o, a, r[1], how_))
    g.commit()
    if not quiet:
        print(f"  the reference «{r[0]}» and the exact ways agree in {k} of {n}: its reliability is {B.rate(k, n):.3f}; its origin is right in {a:.4f} of what it says")
        for (w, y), (k_, n_) in sorted(st.items(), key=lambda x: -x[1][1]): print(f"    {w}, {y}: the value of the reference in {k_} of {n_}, reliability {B.rate(k_, n_):.3f}")
    return st
def verdicts(g):                                     # how much a verdict "the answer was wrong" says against the bond that gave the answer
    # The teacher judges an answer, not a bond. A bond that is true may give an answer judged wrong: the question asked
    # another thing, or the right answer was written in other words. How often? The bonds of the reference are true
    # (table source), so: of its bonds that gave an answer, the share judged wrong is P(wrong verdict | true bond).
    # A bond of the reference is what it affirms: a value it denies is no true bond.
    # A false bond cannot give the teacher's answer, so P(wrong verdict | false bond) = 1, and the verdict weighs
    # ln(1 / P(wrong verdict | true bond)): it speaks against the bond with the reliability 1 / (1 + that share).
    n, k = g.execute(f"""select count(*), coalesce(sum(bad), 0) from (select max(sign < 0) bad from say e where who = 'experience' and {IN('e.')} and exists
                        (select 1 from say c where c.src = e.src and c.concept = e.concept and c.obj = e.obj and c.who = ? and c.sign > 0 and {IN('c.')}) group by src, concept, obj)""", ((ref(g) or ("",))[0],)).fetchone()
    q = 1.0 / (1.0 + B.rate(k, n)); g.execute("update source set q = ?, right = ?, total = ? where who = 'experience'", (q, k, n)); g.commit(); return q, k, n
def witness(who, way): return who + ":" + way if way else who                 # a witness is a name and a way of saying
def sayer(w): return w.partition(":")[0]             # the name of a witness, whatever its way: the reference may name a way too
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
def depend(g, half=None, quiet=True):                # who copies whom is measured from the log, all of it -> the function of the shares
    # half: only the things of this parity, and nothing is stored (check() measures on one half and checks on the other).
    t0 = time.time(); S = sources(g)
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
    S = sources(g); src = whose(S); share = depend(g, half=0, quiet=False); t0 = time.time(); R, RO = ref(g) or ("", ""); ac = S.of.get(RO, (1.0,))[0]; met = lambda b, k: B.trusted(b, ac, k)     # the reference (the card) too is an origin of the same world: right, it says the true value; wrong, any of the k other states
    ways = (("one layer, all independent", lambda T, R: B.judge(R), lambda b, k: b), ("two layers, the extractors of an origin independent", lambda T, R: B.judge(T, True, None, src), met),
            ("two layers, the measured copies", lambda T, R: B.judge(T, True, share, src), met))
    stat = {w: [0, 0, 0.0, 0.0, collections.defaultdict(lambda: [0, 0, 0.0])] for w, _, _ in ways}
    for _, ls in lines(g, "and src % 2 = 1", ()):
        T = said(S, ls); card = sorted({o for o, w, p, sign in T if sayer(w) == R and sign > 0}); rest = [(t, r) for t, r in zip(T, said(S, ls, True)) if sayer(t[1]) != R]
        if len(card) != 1 or len({t[1] for t, _ in rest if t[3] > 0}) < 2 or any((r[2] >= B.CERTAIN and src(r[1])[1] >= 1.0) or r[3] < 0 for _, r in rest): continue
        for w, f, see in ways:
            P = f([t for t, _ in rest], [r for _, r in rest]); o = max(P, key=P.get); b = min(0.999999, max(1e-6, see(P[o], len(P)))); r = o == card[0]; st = stat[w]
            st[0] += 1; st[1] += r; st[2] += b; st[3] -= np.log(b if r else 1.0 - b); bn = st[4][min(9, int(b * 10))]; bn[0] += 1; bn[1] += r; bn[2] += b
    print(f"the check on the other half: the things where the reference and two more witnesses speak; the reference is hidden  [{time.time()-t0:.0f} s]")
    for w, _, _ in ways:
        n, k, h, ls, bins = stat[w]
        if not n: print("  nothing to check by"); return
        print(f"  {w}: {n} values; right {k/n:.4f}, the beliefs promised {h/n:.4f}; the logarithmic score {ls/n:.4f} (less is better)")
        for i in sorted(bins): bn = bins[i]; print(f"      believed {i/10:.1f} - {(i+1)/10:.1f}: {bn[0]:7d} values, right {bn[1]/bn[0]:.3f}, promised {bn[2]/bn[0]:.3f}")
def extractors(g, quiet=True):                       # the precision and the recall of every extractor, concept by concept, against the cards
    # precision: of the values it read, the share that the card gives. recall: of the card values that its origin does
    # say (some extractor of the origin read it), the share that this one read. Neither takes part in the beliefs: they are
    # printed (told). The recall tells how much of what is written the extractor leaves unread. Counted where the card gives one value:
    # said - every value the extractor read there; right - the card value among them; found - the card value read by any extractor of the origin.
    S = sources(g); src = whose(S); said_ = collections.Counter(); right = collections.Counter(); found = collections.Counter(); R = (ref(g) or ("",))[0]
    for f, ls in lines(g, "", ()):
        T = said(S, ls, True); card = {o for o, w, p, sign in T if sayer(w) == R and sign > 0}
        if len(card) != 1: continue
        by = collections.defaultdict(lambda: collections.defaultdict(set))
        for o, w, p, sign in T:
            if sayer(w) != R and sign > 0: by[src(w)[0]][w].add(o)
        for org, ws in by.items():
            for w, v in ws.items(): said_[(w, f)] += len(v); right[(w, f)] += bool(card & v)
            found[(org, f)] += any(card & v for v in ws.values())
    g.execute("delete from extractor"); g.executemany("insert into extractor values (?,?,?,?,?)", [(w, f, n, right[(w, f)], found[(src(w)[0], f)]) for (w, f), n in said_.items()]); g.commit()
    if not quiet: told(g)
def told(g, concept=None):                           # the extractors in words
    for n, a, k, how_ in g.execute("select name, a, checked, how from origin order by name"): print(f"the origin «{n}» is right in {a:.4f} of what it says ({how_})")
    print("extractor, concept: precision = right of the values it said (against the reference); recall = right of the values of the reference its origin gives")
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
    g.execute(MARKS.replace("SCOPE", scope), (IS,)); out = []; whom = whose(S); WHO = named(g)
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
    def __init__(s, d): s.c = sqlite3.connect(disk.world(d)); s.m = {}      # the book of names: in the store of the world
    def meant(s, words):                             # the things people mean by these words, with how many times
        w = re.sub(r"\s+", " ", words).strip().lower()
        if w not in s.m:
            if len(s.m) > 400000: s.m.clear()
            s.m[w] = s.c.execute("select art, n from name where name = ? order by art", (w,)).fetchall()
        return s.m[w]
def weigh(g, who, quiet=True):                       # a source is checked against the reference: where both speak of one concept of one thing, do they say the same?
    row = g.execute("select origin from source where who = ?", (who,)).fetchone(); r = ref(g) or ("", "")
    if not row: sys.exit(f"there is no witness «{who}»")
    n, k = g.execute(f"select coalesce(sum({MET}), 0), coalesce(sum({SAME}), 0) from say l join say c on c.src = l.src and c.concept = l.concept and c.who = ? where l.who = ? and {BOTH}", (r[0], who)).fetchone()
    measured(g, who, k, n, "measured: the source and the reference say the same of one concept of one thing")
    if row[0] == who:                                # a source of its own origin: a typed file is read exactly, so every miss is the origin's (or the reference's); no surer than its checks allow
        ac = g.execute("select a from origin where name = ?", (r[1],)).fetchone(); a = min(B.rate(k, n) / (ac[0] if ac else 1.0), B.rate(n, n))
        g.execute("insert or replace into origin values (?, ?, ?, ?)", (who, a, r[1], f"measured: the source and the reference say the same in {k} of {n}; the reference is right in {ac[0] if ac else 1.0:.4f}"))
    g.commit()
    if not quiet: print(f"  the witness «{who}» agrees with the reference in {k} of {n}: its reliability is {B.rate(k, n):.3f}" + ("" if n else " - nothing to check it by, it weighs nothing yet"))
def weights(g):                                      # everything the bonds of every thing depend on, as one value: did a measure move?
    return repr([g.execute(q).fetchall() for q in ("select who, origin, p, q from source order by 1", "select name, a from origin order by 1", "select a, b, ab, ba from copies order by 1, 2",
                                                     "select name, value from model order by 1", "select who, way, p from say where who in (select who from source where mode = 'ways') group by 1, 2", "select concept from many order by 1")])
def settle(g, touched=None, quiet=True):             # after new knowledge: the witnesses are measured, then the bonds are judged -> were the bonds of every thing judged?
    # A measure belongs to a witness, not to a thing: when one moves, every bond that the witness speaks of moves with it.
    # So the bonds of the touched things are judged anew when no measure moved, and all of them when one did.
    # Every measure is taken before that is decided, and each before the measures that read it: what a verdict "wrong" weighs (verdicts)
    # is read by the copies (depend) and by the bonds, so it is measured here, before both, and is one of the weights that are compared.
    # What the log gives no more is not kept: the accuracy of every origin is measured anew or is not there, and a witness measured as a whole
    # that has no line left is a witness nobody checked (its claims were taken back, or their stages are left out) - as a store poured anew from the same events has it.
    # The measures are written each by its own commit, the bonds after them. A stop between leaves bonds older than the weights, and the next call would find
    # no measure moved: so a mark is written first and taken away last, and where it stands the bonds of every thing are judged.
    was = weights(g) if touched is not None and g.execute("select 1 from edge limit 1").fetchone() and not g.execute("select 1 from behind").fetchone() else None
    g.execute("insert or ignore into behind values ('edge')"); g.commit()
    g.execute("delete from origin"); g.execute(f"update source set p = null, right = null, total = null, how = ? where mode is null and total is not null and who not in (select who from say where {IN('')})", (UNCHECKED,))
    accuracy(g, quiet)
    for w, in g.execute(f"select who from source where mode is null and who in (select distinct who from say where {IN('')})").fetchall(): weigh(g, w, quiet)
    verdicts(g); depend(g, quiet=quiet); every = was is None or weights(g) != was
    if os.environ.get("POUR_DIES") == "settle": os._exit(9)      # the trial of a stop between the measures and the bonds (kb/pour_test.py)
    bonds(g, None if every else touched); extractors(g); g.execute("delete from behind"); g.commit(); return every
def unfit(d, names):                                 # fitted files that stand on what has changed are taken out of the store d -> the names that were there
    gone = []                                        # with each goes what a fit that was stopped left beside it: the next fit would mend the set by putting the old file back (kb/choose.py, mend)
    for f in names:
        for x in (f,) + tuple(how + f for how in BESIDE):
            if os.path.lexists(d + "/" + x): os.remove(d + "/" + x); gone.append(x)
    return gone
def keep(g):                                         # before the bonds are judged: which thing has a bond of which concept is written down, to be compared after (moved)
    g.execute("drop table if exists temp.had"); g.execute("create temp table had as " + BONDS, (IS,))
def moved(g):                                        # after the bonds were judged: did a thing get or lose a bond of a concept since keep()? Nothing kept: it is not known, and is taken as changed
    if not g.execute("select 1 from sqlite_temp_master where name = 'had'").fetchone(): return True
    m = g.execute(f"select 1 from (select * from had except {BONDS}) union all select 1 from ({BONDS} except select * from had) limit 1", (IS, IS)).fetchone()
    g.execute("drop table had"); g.commit(); return bool(m)
def renew(d, g, touched=None, quiet=True):           # after the log or the stages were changed outside a pour (a stage left out or let back, lessons fed; touched: the things of the changed lines)
    # -> (were the bonds of every thing judged, the fitted files taken away). What a pour does after its books (kb/pour.py, finish), by the same functions: every
    # measure, the copies, the bonds, the extractors (settle); and where a thing got or lost a bond of a concept, what was fitted on the kinds goes. Call keep(g) before the change.
    every = settle(g, touched, quiet); return every, unfit(d, FITS) if moved(g) else []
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
    ARGS = {"settle": (0, 0), "sources": (0, 0), "depend": (0, 0), "copies": (0, 0), "check": (0, 0), "origins": (0, 0), "extractors": (0, 1), "off": (1, 1), "on": (1, 1), "stages": (0, 0), "bonds": (0, 0), "show": (1, 1), "why": (1, 2)}      # a command: the fewest and the most words after it
    USAGE = "usage: graph.py STORE TOK.json settle | sources | depend | copies | check | origins | extractors [measure | CONCEPT] | off STAGE | on STAGE | stages | bonds | show NAME | why TITLE [CONCEPT]"
    if len(sys.argv) < 4 or sys.argv[3] not in ARGS or not ARGS[sys.argv[3]][0] <= len(sys.argv) - 4 <= ARGS[sys.argv[3]][1]: sys.exit(USAGE)      # the words are checked before anything is opened
    d, tokp, cmd = sys.argv[1:4]; arg = sys.argv[4:]
    if not os.path.exists(d + "/graph.sqlite"): sys.exit(f"{d}: there is no graph here (graph.sqlite): a graph is made by a pour (kb/pour.py), not by this command")
    gone = lambda x: print("fitted on the kinds of things, which have changed, and taken away: " + ", ".join(x) + ": fit again (kb/session.py fit, then kb/compose.py fit)") if x else None
    if cmd == "settle":
        t0 = time.time(); g = opened(d); keep(g); gone(renew(d, g, quiet=False)[1]); n, k = g.execute("select count(*), sum(fact) from edge where concept != ?", (IS,)).fetchone()
        print(f"graph: {n} bonds, {k} of them facts (believed at {FACT} or more) [{time.time()-t0:.0f} s]")
    elif cmd == "sources":
        for who, origin, p, right, total, how_, q in opened(d).execute("select who, origin, p, right, total, how, q from source order by who"):
            print(f"{who} (origin {origin}): " + ("-" if p is None else "certain" if p >= B.CERTAIN else f"{p:.3f}") + (f", against {q:.3f}" if q is not None else "") + (f", {right} of {total}" if total is not None else "") + f"; {how_}")
    elif cmd in ("off", "on"):
        g = opened(d); srcs = {a for (a,) in g.execute("select distinct src from say where stage = ?", (arg[0],))}
        if not srcs:                                 # no line of the log is of this stage: there is nothing to leave out; a stage that was left out and whose lines were taken back since is let back, or a later pour under its name would be left out unasked
            if cmd == "on" and g.execute("delete from stageoff where name = ?", (arg[0],)).rowcount: g.commit(); print(f"stage {arg[0]} holds no testimony now: it is left out no more; nothing is judged anew"); sys.exit(0)
            sys.exit(f"there is no stage «{arg[0]}»")
        keep(g); g.execute("insert or ignore into stageoff values (?)" if cmd == "off" else "delete from stageoff where name = ?", (arg[0],)); g.commit(); every, x = renew(d, g, srcs)
        print(f"stage {arg[0]} is {'left out' if cmd == 'off' else 'back'}: the copies and the extractors are measured anew, the bonds of {'every thing' if every else str(len(srcs)) + ' things'} are judged anew"); gone(x)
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
