# qa_eval.py - how often is the answer right? 70 hand-written questions, each with the string a right answer must hold.
# An answer counts as right when the answer sentence contains that string (a lenient measure: it is said in the report).
# usage: python3 -I kb/qa_eval.py data/kb data/tok.json kb/questions.tsv [-v]
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kb import KB
kb = KB(sys.argv[1], sys.argv[2]); qs = [l.rstrip("\n").split("\t") for l in open(sys.argv[3], encoding="utf-8") if l.strip()]
verbose = "-v" in sys.argv
def right(r, gold): return bool(r) and any(g.lower() in (" " + r["answer"] + " ").lower() for g in gold.split("|"))
for name, kw in (("pass 1 only (search the whole store)", dict(passes=1, check=False)), ("pass 1 + pass 2 (read the article in question)", dict(passes=2, check=False)),
                 ("pass 1 + pass 2 + check by a second passage", dict(passes=2, check=True))):
    t0 = time.time(); res = [(q, g, kb.ask(q, **kw)) for q, g in qs]; dt = time.time() - t0
    ok = [right(r, g) for q, g, r in res]
    print(f"{name}: {sum(ok)}/{len(qs)} right = {sum(ok)/len(qs)*100:.0f}%; {dt/len(qs)*1000:.0f} ms per question")
    if kw["passes"] == 2 and not kw["check"]:
        has = lambda txt, g: any(x.lower() in (" " + txt + " ").lower() for x in g.split("|"))
        print(f"  the right fact is among the 10 best sentences: {sum(bool(r) and has(' | '.join(r['top']), g) for q, g, r in res)}/{len(qs)}; "
              f"in the 40 passages of pass 1: {sum(bool(r) and has(' '.join(' '.join(kb.sents(p)) for p, _ in r['found']), g) for q, g, r in res)}/{len(qs)}")
    if kw["check"]:
        conf = [bool(r and r["confirmed"]) for q, g, r in res]; nc = sum(conf)
        print(f"  confirmed answers: {nc}/{len(qs)}; right among confirmed {sum(o for o, c in zip(ok, conf) if c)}/{nc}; right among unconfirmed {sum(o for o, c in zip(ok, conf) if not c)}/{len(qs)-nc}")
        if verbose:
            for (q, g, r), o in zip(res, ok): print(f"  {'+' if o else '-'}{'c' if r and r['confirmed'] else ' '} {q} -> {r['answer'][:150] if r else None}  [{r['source'] if r else ''}]")
# the reader: a vote for the fact itself. Strict measure: the word it names must be the right one.
t0 = time.time(); res = [(q, g, kb.answer(q)) for q, g in qs]; dt = time.time() - t0
def strict(r, gold): return bool(r) and any(g.strip().lower() in r["key"].lower() or (len(r["key"]) > 2 and r["key"].lower() in g.lower()) for g in gold.split("|"))
ok = [strict(r, g) for q, g, r in res]; conf = [bool(r and r["confirmed"]) for q, g, r in res]; nc = sum(conf)
print(f"reader (vote for the fact): {sum(ok)}/{len(qs)} right = {sum(ok)/len(qs)*100:.0f}% by the strict measure; the answer sentence holds the fact in {sum(right(r, g) for q, g, r in res)}/{len(qs)}; {dt/len(qs)*1000:.0f} ms per question")
for th in (0.55, 0.6, 0.65, 0.7):
    c2 = [bool(r) and r["conf"] >= th and r["articles"] >= 2 for q, g, r in res]
    print(f"  confidence >= {th}: answers {sum(c2)}/{len(qs)}, right among them {sum(o for o, c in zip(ok, c2) if c)}/{sum(c2)}; right among the rest {sum(o for o, c in zip(ok, c2) if not c)}/{len(qs)-sum(c2)}")
print(f"  sure answers: {nc}/{len(qs)}, right among them {sum(o for o, c in zip(ok, conf) if c)}/{nc}; not sure: {len(qs)-nc}, right among them {sum(o for o, c in zip(ok, conf) if not c)}/{len(qs)-nc}")
if verbose:
    for (q, g, r), o in zip(res, ok): print(f"  {'+' if o else '-'}{'s' if r and r['confirmed'] else ' '} {q} -> {r['key'] if r else None} ({r['conf']:.2f}, {r['articles']} art; also {', '.join(r['others'])})" if r else f"  -  {q} -> None")
