# talk_exam.py - the examination of the facts of a talk said in words (docs/talk.md): dialogs in, right / declined / wrong out.
#
# Every turn of a dialog is given to the reader (lang/uk/utter.py) and to the talk (kb/talk.py), as a user would say it.
#   a statement   right - all that holds in the talk is what the examiner wrote; declined - the model said it did not
#                 read it (or asked back) and kept nothing; wrong - anything else
#   a question    right - the answer has the key ("?": the model says it does not know; "??": it asks back);
#                 declined - it said it does not know, did not read, or asked back where a key was expected; wrong - another answer
# A state is compared as the examiner wrote it: a thing and a value by their keys (kb/mark.py), one triple for one.
# One unread statement makes the whole state of every later turn differ, so a statement is counted a second way too:
# by the fact it added itself - kept what was said; kept nothing where nothing was to keep; kept nothing where a
# fact was said; kept a wrong fact.
#
# usage: python3 -I teacher/talk_exam.py FILE [show] [from=N] [to=N] [w=FILE]      show: the turns that are not right; w: the fitted weights (data/kb/talk.json when it is there)
import sys, os, json, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "kb")); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lang", "uk"))      # the reader of a user's words is of the language
import mark, own, talk, utter
CONCEPTS = own.concepts(os.path.join(HERE, "..", "lang", "uk", "talk-concepts.jsonl"))      # what the teacher declares for a talk (docs/talk.md)
WEIGHTS = os.path.join(HERE, "..", "data", "kb", "talk.json")
def same(model, gold):                               # is the state of the model the state the examiner wrote? one triple for one
    if len(model) != len(gold): return False
    fit = [[i for i, (a, b, x) in enumerate(model) if b == c and mark.right(a, t) and mark.right(str(x), str(v))] for t, c, v in gold]; of = {}
    def put(g, seen):                                # give the triple of the examiner a triple of the model; one that is taken moves to another when it can
        for i in fit[g]:
            if i in seen: continue
            seen.add(i)
            if i not in of or put(of[i], seen): of[i] = g; return True
        return False
    return all(put(g, set()) for g in range(len(gold)))      # the most pairs there can be, in whatever order the triples stand
def change(a, b): return [x for x in b if x not in a], [x for x in a if x not in b]       # what a turn changed: (the triples that came, the triples that went)
def new(w=None): return talk.Talk(own.Own(CONCEPTS, lambda x: False), me="я", w=w)
def walk(R, d, w=None):                              # a dialog -> [(the turn, "right" | "declined" | "wrong", what the model did, its state, the fact it added judged by itself)]
    T = new(w); out = []; gold = []
    for t in d["turns"]:
        before = T.holds(); r = T.hear(R.read(t["say"])); now = T.holds(); fact = None
        if t["kind"] == "tell":
            v = "right" if same(now, t["state"]) else "declined" if r["did"] in ("lost", "ask back", "unknown") and now == before else "wrong"
            cm, cg = change(before, now)[0], change(gold, t["state"])[0]
            fact = "kept nothing, rightly" if not cm and not cg else "kept nothing, a fact was said" if not cm else "kept what was said" if same(cm, cg) else "kept a wrong fact"
        else:
            said = [R.say(r["concept"], x["label"], x["way"]) for x in r["values"]] if r["did"] == "answer" else []; r = dict(r, said=said)
            if t["key"] == "?": v = "right" if r["did"] == "unknown" else "wrong" if r["did"] == "answer" else "declined"
            elif t["key"] == "??": v = "right" if r["did"] == "ask back" else "wrong" if r["did"] == "answer" else "declined"
            else: v = ("right" if len(said) == 1 and mark.right(said[0], t["key"]) else "wrong") if r["did"] == "answer" else "declined"
            if now != before: v = "wrong"            # a question changes nothing
        out.append((t, v, r, now, fact)); gold = t.get("state", gold)
    return out
def score(D, R, w=None, show=False):                 # dialogs -> the counts of the examination
    S = {"all": collections.Counter(), "tell": collections.Counter(), "ask": collections.Counter(), "tag": collections.defaultdict(collections.Counter), "fact": collections.Counter(), "sure": collections.Counter(), "whole": 0, "dialogs": len(D)}
    for d in D:
        W = walk(R, d, w); S["whole"] += all(x[1] == "right" for x in W)
        for t, v, r, now, fact in W:
            S["all"][v] += 1; S[t["kind"]][v] += 1
            for g in t.get("tags", []): S["tag"][g][v] += 1
            if fact: S["fact"][fact] += 1
            if r["did"] == "answer": S["sure"][(bool(r.get("sure", True)), v == "right")] += 1
            if show and v != "right": print(f"  {d['dialog']}: {t['say']}\n    {v}: the model {json.dumps({k: x for k, x in r.items() if k != 'values'}, ensure_ascii=False)[:200]}\n    state {json.dumps(now, ensure_ascii=False)[:240]}\n    wants {json.dumps(t.get('state') if t['kind'] == 'tell' else t['key'], ensure_ascii=False)[:240]}")
    return S
def report(name, S, tags=True):
    line = lambda c: f"right {c['right']:4d}  declined {c['declined']:4d}  wrong {c['wrong']:4d}  of {sum(c.values()):4d}  ({c['right'] / max(1, sum(c.values())):.2f} right)"; F = S["fact"]; U = S["sure"]
    print(f"{name}: {S['dialogs']} dialogs, {sum(S['all'].values())} turns\n  all turns        {line(S['all'])}\n  statements       {line(S['tell'])}\n  questions        {line(S['ask'])}")
    print(f"  statements, each by the fact it added: kept what was said {F['kept what was said']}; kept nothing, rightly {F['kept nothing, rightly']}; kept nothing, a fact was said {F['kept nothing, a fact was said']}; kept a wrong fact {F['kept a wrong fact']} ({100 * F['kept a wrong fact'] / max(1, sum(F.values())):.1f} in 100)")
    print(f"  answers said as sure: {U[(True, True)] + U[(True, False)]}, wrong of them {U[(True, False)]}; said as not sure: {U[(False, True)] + U[(False, False)]}, wrong of them {U[(False, False)]}; whole dialogs right: {S['whole']} of {S['dialogs']}")
    for g in sorted(S["tag"]) if tags else (): print(f"  {g:16s} {line(S['tag'][g])}")
if __name__ == "__main__":
    num = lambda x: x.isascii() and x.isdigit(); odd = [a for a in sys.argv[2:] if a != "show" and not (a[:5] == "from=" and num(a[5:])) and not (a[:3] == "to=" and num(a[3:])) and not (a[:2] == "w=" and a[2:])]
    if len(sys.argv) < 2 or not os.path.isfile(sys.argv[1]) or odd or len({a.split("=")[0] for a in sys.argv[2:]}) != len(sys.argv[2:]): sys.exit("usage: talk_exam.py FILE [show] [from=N] [to=N] [w=FILE]      FILE: a notebook of dialogs, a dialog a line")
    f = sys.argv[1]; arg = lambda k, d: next((a[len(k) + 1:] for a in sys.argv if a.startswith(k + "=")), d); wf = arg("w", None)
    if wf and not os.path.isfile(wf): sys.exit(f"no file {wf}: weights that are named must be there")
    D = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]; D = D[int(arg("from", 0)):int(arg("to", len(D)))]; wf = wf or WEIGHTS; w = json.load(open(wf, encoding="utf-8")) if os.path.exists(wf) else None
    none = [d.get("dialog") for d in D if not d.get("turns")]
    if not D or none: sys.exit(f"{f}: " + (f"the dialog {none[0]} has no turn" if none else "no dialog"))
    if w is None: print("no fitted weights: no reading of the reader is believed")
    report(f, score(D, utter.Reader(), w, "show" in sys.argv))
