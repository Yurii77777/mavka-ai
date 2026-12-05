# wiki_fill.py - a tool of the teacher: facts read from the text by rules. The school of the teacher (teacher/wiki_school.py) left rules to read a fact from the text, each with
# its measured rate of right answers, and taught the store to tell the owner of an article by its first sentence.
# Here every article is read: first its owner (a person, a work, a place ...), then only the rules of the concepts that
# such an owner has - a village is not asked for a date of birth. Where the card of an article does not give a concept,
# the text may. The result is the table fact(art, concept, val, prec) on the desk of the teacher; teacher/wiki_claims.py
# writes it as claims of the witness "text", each as reliable as its rule.
# usage: python3 -I teacher/wiki_fill.py data/kb data/tok.json
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wiki
from common import stem, WORD
from kb import KB
from wiki_school import grab, guess, ownerof
d, tokp = sys.argv[1:3]; kb = KB(d, tokp); c = wiki.desk(d); t0 = time.time(); SURE = 0.8
OW = {}
for c_, o in c.execute("select concept, owner from owner"): OW.setdefault(c_, []).append(o)
R = {}
for f, t, side, sh, prec, n in c.execute("select concept, stem, side, shape, prec, n from rule"): R.setdefault(t, []).append((f, side, sh, prec))
kw = {}
for x, o, lp in c.execute("select stem, owner, lp from kindword"): kw.setdefault(x, {})[o] = lp
prior = dict(c.execute("select owner, lp from kindprior")); have = {}
for a, f in c.execute("select art, concept from know"): have.setdefault(a, set()).add(f)
idx, tstems, _ = kb.titleindex()
print(f"rules: {sum(len(v) for v in R.values())} on {len(R)} words [{time.time()-t0:.0f} s]", flush=True)
c.executescript("drop table if exists fact; create table fact(art integer, concept text, val text, prec real);")
arts = c.execute("select id, p0, np from art").fetchall(); rows = []; nart = 0; kinds = {}
for n, (a, p0, np_) in enumerate(arts):
    got = {}; mine = have.get(a, ()); who = ownerof(mine, OW) if mine else None; first = True
    for p in range(p0, p0 + min(np_, 4)):
        for x in kb.sents(p):
            words = WORD.findall(x); st = None
            if first:
                first = False
                if who is None:
                    st = [stem(y) for y in words]; o, pr = guess(set(st[:40]) - set(tstems[a]), kw, prior); who = o if pr >= SURE else ""
                kinds[who or "-"] = kinds.get(who or "-", 0) + 1
            if not who: break
            for i, w in enumerate(words):
                rs = R.get(stem(w))
                if not rs: continue
                if st is None: st = [stem(y) for y in words]
                for f, side, sh, prec in rs:
                    if who not in OW[f] or f in mine or (f in got and got[f][0] >= prec): continue
                    e = grab(words, st, i, side, sh)
                    if e: got[f] = (prec, e[0])
        if not who: break
    if got: nart += 1; rows += [(a, f, v, pr) for f, (pr, v) in got.items()]
    if len(rows) > 200000: c.executemany("insert into fact values (?,?,?,?)", rows); rows = []
c.executemany("insert into fact values (?,?,?,?)", rows); c.execute("create index fact_art on fact(art)"); c.commit()
tot = c.execute("select count(*) from fact").fetchone()[0]
print(f"owners of the articles: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items(), key=lambda x: -x[1])))
print(f"done in {time.time()-t0:.0f} s: {tot} facts read from the text for {nart} articles of {len(arts)}")
for f, k in c.execute("select concept, count(*) from fact group by concept order by 2 desc"): print(f"  {f}: {k}")
