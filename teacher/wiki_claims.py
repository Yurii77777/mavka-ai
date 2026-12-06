# wiki_claims.py - a tool of the teacher: what the desk holds about the things of the encyclopedia -> events (kb/typed.py).
#   concept  every concept of the textbook (teacher/textbook.tsv)
#   witness  card  - the cards; the reference the others are measured against
#            text  - the text of the articles, read by a rule or a pattern; every claim carries the reliability of its rule
#            lead  - the first sentence, by a typed template, by a date in the brackets or by the place after it; every way is measured apart,
#                    the typed templates are read exactly
#            title - what stands in the brackets of a title; it says marks only
#   claim    the clean cards (know), the facts read by the rules (fact), the typed first sentences (lead) - stage "school";
#            the marks by which a thing is told from its namesakes - stage "marks"
# Which thing a value names is decided here: of the things so named, the one the article itself links to, or the one
# that most people mean (the book of names of the store). The model takes the decision as it is written.
# usage: python3 -I teacher/wiki_claims.py data/kb data/tok.json teacher/textbook.tsv data/events/ukwiki/claims.jsonl
import sys, os, re, time, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wiki
import numpy as np
from common import stems, stem, WORD
from typed import event, IS
from kb import KB
import graph as G, belief as B
from wiki_school import textbook, guess, ownerof, clean
RIVAL = 0.05; SEEN = 5                               # a namesake: a thing that 5% of the people mean by a name said 5 times or more
d, tokp, tbp, out = sys.argv[1:5]; t0 = time.time(); BY = "teacher/wiki_claims.py"
kb = KB(d, tokp); c = wiki.desk(d); nm = G.Names(d); off = np.fromfile(d + "/links/off.i64", np.int64); dst = np.memmap(d + "/links/dst.i32", dtype=np.int32, mode="r")
TB = textbook(tbp); shape = {c_: sh for c_, sh, ow, fs in TB}; sid = dict(c.execute("select id, sid from art")); n = collections.Counter(); res = collections.Counter()
fo = open(out, "w", encoding="utf-8")
def E(id, rec): fo.write(event(id, wiki.SOURCE, rec, by=BY, ver="1")); n[rec["type"] + (" " + rec["stage"] if "stage" in rec else "")] += 1
for c_, sh, ow, fs in TB: E(f"{wiki.SOURCE}/concept/{c_}", {"type": "concept", "concept": c_, "kind": sh})
of = wiki.fields(tbp, brackets=True)
E(f"{wiki.SOURCE}/witness/card", {"type": "witness", "witness": "card", "of": "card", "reference": True, "how": "the cards of the encyclopedia"})
E(f"{wiki.SOURCE}/witness/text", {"type": "witness", "witness": "text", "of": "body", "measure": "lines", "how": "every line carries the reliability of its own rule or pattern"})
E(f"{wiki.SOURCE}/witness/lead", {"type": "witness", "witness": "lead", "of": "body", "measure": "ways", "exact": sorted(f for f in of if f.startswith("{{")), "how": "every line carries the reliability of its way of saying, measured against the cards"})
E(f"{wiki.SOURCE}/witness/title", {"type": "witness", "witness": "title", "of": "title", "measure": "marks", "how": "only for the marks, which are not judged"})
linked = (None, None)
def value(a, concept, val, key):                     # the thing a value names, or the value in its one writing
    global linked
    if shape.get(concept, "word") == "num": x = wiki.number(key); return {"number": x} if x else {"text": key}
    if shape.get(concept, "word") == "year": return {"text": key}
    if linked[0] != a: linked = (a, set(int(x) for x in dst[int(off[a]):int(off[a + 1])]))
    b, _ = nm.thing(a, val, key, linked[1]); res[b is not None] += 1
    return {"thing": sid[b]} if b is not None else {"text": key}
# A card speaks with the reliability of the cards. A fact that the rules read from the text speaks with the reliability
# of its rule: right in prec of the n cards that checked it.
for a, concept, val, key in c.execute("select art, concept, val, key from know order by rowid").fetchall():
    E(f"{sid[a]}/card/{concept}", {"type": "claim", "thing": sid[a], "concept": concept, "value": value(a, concept, val, key), "key": key, "said": val, "witness": "card", "stage": "school"})
print(f"cards: {n['claim school']} claims [{time.time()-t0:.0f} s]", flush=True); k0 = n["claim school"]
rn = {}
for f, pr, k in c.execute("select concept, prec, n from rule"): rn[(f, round(pr, 6))] = min(k, rn.get((f, round(pr, 6)), k))
for a, concept, val, prec in c.execute("select art, concept, val, prec from fact order by rowid").fetchall():
    k = rn.get((concept, round(prec, 6)), 0)
    E(f"{sid[a]}/rule/{concept}", {"type": "claim", "thing": sid[a], "concept": concept, "value": value(a, concept, val, val), "key": val, "witness": "text", "way": "rule", "p": B.rate(prec * k, k), "stage": "school"})
print(f"facts read by the rules: {n['claim school'] - k0} claims; values that name a thing: {res[True]} of {res[True] + res[False]} [{time.time()-t0:.0f} s]", flush=True); k0 = n["claim school"]
# The first sentences. A place in the brackets is believed only for a thing whose owner has the concept; the owner is told
# as the rules tell it (teacher/wiki_fill.py): by the concepts of the card, or by the words of the first sentence.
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
# two ways of saying, and the model measures each apart.
typed = set(wiki.templates(c, tbp))
for a, field, val in c.execute("select art, field, val from lead order by rowid").fetchall():
    concept = of.get(field)
    if not concept or shape.get(concept) not in ("year", "name"): continue
    if field[0] == "(" and owner(a) not in OW.get(concept, ()): continue
    if shape[concept] == "name":                     # the place after a date of the brackets
        key = clean(val, "name")
        if key: E(f"{sid[a]}/lead/{field}", {"type": "claim", "thing": sid[a], "concept": concept, "value": value(a, concept, val, key), "key": key, "said": val, "witness": "lead", "way": field, "stage": "school"})
        continue
    y = wiki.year(val)
    if y:
        way = field + " by a template" if field[0] == "(" and (a, concept) in typed else field
        E(f"{sid[a]}/lead/{way}", {"type": "claim", "thing": sid[a], "concept": concept, "value": {"text": y}, "key": y, "said": val, "witness": "lead", "way": way, "stage": "school"})
print(f"typed first sentences: {n['claim school'] - k0} claims [{time.time()-t0:.0f} s]", flush=True)
# the marks: a thing that shares a name with another thing is told from it by the words of its own definition and title
rival = set(); cur = None; grp = []
def close():
    tot = sum(k for _, k in grp)
    if tot >= SEEN:
        big = [a for a, k in grp if k >= RIVAL * tot]
        if len(big) > 1: rival.update(big)
for name, a, k in nm.c.execute("select name, art, n from name order by name"):
    if name != cur: close(); cur = name; grp = []
    grp.append((a, k))
close()
for a in sorted(rival):
    title, p0 = c.execute("select title, p0 from art where id = ?", (a,)).fetchone(); ts = set(stems(re.sub(r"\(.*?\)", "", title))); first = " ".join(kb.sents(p0))      # the lead paragraph is the definition
    for t in sorted(set(stems(" ".join(re.findall(r"\((.*?)\)", title))))):
        E(f"{sid[a]}/mark/title/{t}", {"type": "claim", "thing": sid[a], "concept": IS, "value": {"text": t}, "key": t, "witness": "title", "stage": "marks"})
    for t in list(dict.fromkeys(stems(first)))[:40]:
        if t not in ts and len(t) > 2: E(f"{sid[a]}/mark/text/{t}", {"type": "claim", "thing": sid[a], "concept": IS, "value": {"text": t}, "key": t, "witness": "text", "stage": "marks"})
fo.close(); print(f"{out}: " + ", ".join(f"{k} {v}" for k, v in n.items()) + f"; {len(rival)} things have a namesake [{time.time()-t0:.0f} s]")
