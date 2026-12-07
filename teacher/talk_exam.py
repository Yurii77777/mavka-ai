# talk_exam.py - the examination of the facts of a talk said in words (docs/talk.md): dialogs in, right / declined / wrong out.
#
# Every turn of a dialog is given to the reader (teacher/utter.py) and to the talk (kb/talk.py), as a user would say it.
#   a statement   right - all that holds in the talk is what the examiner wrote; declined - the model said it did not
#                 read it (or asked back) and kept nothing; wrong - anything else
#   a question    right - the answer has the key ("?": the model says it does not know; "??": it asks back);
#                 declined - it said it does not know, did not read, or asked back where a key was expected; wrong - another answer
# A state is compared as the examiner wrote it: a thing and a value by their keys (kb/mark.py), one triple for one.
#
# usage: python3 -I teacher/talk_exam.py FILE [show] [from=N] [to=N]      show: the turns that are not right
import sys, os, json, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "kb")); sys.path.insert(0, HERE)
import mark, own, talk, utter
CONCEPTS = [{"type": "concept", "concept": "місце", "kind": "name", "changes": True}, {"type": "concept", "concept": "ім'я", "kind": "name"}, {"type": "concept", "concept": "вік", "kind": "num", "changes": True}]   # what the teacher declares for a talk (docs/talk.md)
def same(model, gold):                               # is the state of the model the state the examiner wrote? one triple for one
    if len(model) != len(gold): return False
    left = list(model)
    for t, c, v in gold:
        k = next((i for i, (a, b, x) in enumerate(left) if b == c and mark.right(a, t) and mark.right(str(x), str(v))), None)
        if k is None: return False
        left.pop(k)
    return True
def walk(R, d):                                      # a dialog -> [(the turn, "right" | "declined" | "wrong", what the model did, its state)]
    T = talk.Talk(own.Own(own.declared(CONCEPTS), lambda x: False)); out = []; gold = []
    for t in d["turns"]:
        before = T.holds(); r = T.hear(R.read(t["say"])); now = T.holds()
        if t["kind"] == "tell": v = "right" if same(now, t["state"]) else "declined" if r["did"] in ("lost", "ask back", "unknown") and now == before else "wrong"
        else:
            said = [R.say(r["concept"], x["label"], x["way"]) for x in r["values"]] if r["did"] == "answer" else []; r = dict(r, said=said)
            if t["key"] == "?": v = "right" if r["did"] == "unknown" else "wrong" if r["did"] == "answer" else "declined"
            elif t["key"] == "??": v = "right" if r["did"] == "ask back" else "wrong" if r["did"] == "answer" else "declined"
            else: v = ("right" if len(said) == 1 and mark.right(said[0], t["key"]) else "wrong") if r["did"] == "answer" else "declined"
            if v == "wrong" and r["did"] == "answer" and not r.get("sure", True): v = "wrong, said as not sure"
            if now != before: v = "wrong"            # a question changes nothing
        out.append((t, v, r, now, change(before, now), t["kind"] == "tell" and change(gold, t["state"]))); gold = t.get("state", gold)
    return out
def change(a, b):                                    # what a turn changed: (the triples that came, the triples that went)
    return [x for x in b if x not in a], [x for x in a if x not in b]
def step(model, gold):                               # did the turn change what the examiner says it changes? (a turn after a declined one is judged by itself)
    return same(model[0], gold[0]) and len(model[1]) == len(gold[1])
if __name__ == "__main__":
    f = sys.argv[1]; show = "show" in sys.argv; arg = lambda k, d: next((int(a[len(k) + 1:]) for a in sys.argv if a.startswith(k + "=")), d)
    D = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]; D = D[arg("from", 0):arg("to", len(D))]; R = utter.Reader()
    n = collections.Counter(); tag = collections.defaultdict(collections.Counter); whole = 0; tells = collections.Counter(); doubt = collections.Counter(); steps = collections.Counter()
    for d in D:
        W = walk(R, d); whole += all(x[1] == "right" for x in W); doubt = doubt + collections.Counter((x[2].get("sure", True), x[1] == "right") for x in W if x[2]["did"] == "answer")
        for t, v, r, now, dm, dg in W:
            if t["kind"] == "tell": steps["right" if step(dm, dg) else "declined" if not dm[0] and not dm[1] else "wrong"] += 1
            n[v] += 1; tells[v] += t["kind"] == "tell"
            for g in t.get("tags", []): tag[g][v] += 1
            if show and v != "right": print(f"  {d['dialog']}: {t['say']}\n    {v}: the model {json.dumps({k: x for k, x in r.items() if k != 'values'}, ensure_ascii=False)[:200]}\n    state {json.dumps(now, ensure_ascii=False)[:240]}\n    wants {json.dumps(t.get('state') if t['kind'] == 'tell' else t['key'], ensure_ascii=False)[:240]}")
    tot = sum(n.values()); line = lambda c: f"right {c['right']:4d}  declined {c['declined']:4d}  wrong {c['wrong'] + c['wrong, said as not sure']:4d} (said as not sure {c['wrong, said as not sure']:3d})  of {sum(c.values()):4d}  ({c['right'] / max(1, sum(c.values())):.2f} right)"
    print(f"{f}: {len(D)} dialogs, {tot} turns\n  all turns        {line(n)}\n  statements       {line(tells)}\n  questions        {line(n - tells)}")
    print(f"  statements, by what the turn itself changed: right {steps['right']}, nothing kept {steps['declined']}, a wrong change {steps['wrong']}: wrong changes in 100 statements {100 * steps['wrong'] / max(1, sum(steps.values())):.1f}")
    for g in sorted(tag): print(f"  {g:16s} {line(tag[g])}")
    print(f"  whole dialogs right: {whole} of {len(D)}; wrong writes in 100 statements: {100 * tells['wrong'] / max(1, sum(tells.values())):.1f}")
    print(f"  answers said as sure: {doubt[(True, True)] + doubt[(True, False)]}, wrong of them {doubt[(True, False)]}; said as not sure: {doubt[(False, True)] + doubt[(False, False)]}, wrong of them {doubt[(False, False)]}")
