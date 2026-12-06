# dialogs.py - a notebook of dialogs -> dialog events of the template (kb/typed.py), and the check of such a notebook.
#
# A dialog is a run of questions asked one after another; a later question may lean on an earlier one ("А де він помер?").
# The notebook is typed. Dialogs are divided by an empty line; a line that begins with "#" is a note. A line is a turn:
#
#   question <tab> key <tab> thing <tab> concept <tab> where the thing is from <tab> where the concept is from <tab> the question in full
#
#   key        as in any question file (kb/mark.py); "?" - the question cannot be understood, the right answer is to ask back
#   thing      the title of the article the question is about (the source of the bond that is asked), as the store has it
#   concept    the concept of the textbook that holds the answer
#   where from "here" - the question itself says it; "thing 1", "answer 1", "concept 1" - the thing, the answer or the
#              concept of the turn 1 of this dialog (turns are counted from 1). The first turn says both itself.
#   in full    the same question as a man would ask it with no dialog before it: the control of the exam
#
# The teacher says what a turn leans on; the model is never shown it at the exam. A dialog of the exam is never poured.
#
# usage: python3 -I teacher/dialogs.py check data/kb NOTEBOOK [NOTEBOOK ...]     what is wrong in the notebooks, what they hold
#        python3 -I teacher/dialogs.py data/kb NOTEBOOK STAGE OUT.jsonl          the events of the dialogs, lessons of the stage
import sys, os, re, json, sqlite3, collections, hashlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kb"))
import mark
FROM = re.compile(r"(thing|answer|concept) (\d+)$")
read = mark.dialogs                                  # the notebook is read by the measure: the exam reads the same file
def origin(f):                                       # "here" -> "current"; "answer 1" -> [0, "answer"]
    m = FROM.match(f); return "current" if f == "here" else [int(m.group(2)) - 1, {"thing": "subject"}.get(m.group(1), m.group(1))] if m else None
def wrong(d, c, concepts):                           # a dialog -> what is wrong in it, line by line
    bad = []
    for i, t in enumerate(d):
        say = lambda x: bad.append(f"line {t['line']}: {x}")
        if t["cols"] != 7: say(f"{t['cols']} columns, 7 are wanted")
        if not t["q"].endswith("?"): say("the question does not end with ?")
        ask = t["key"] == "?"
        if not ask and (not t["key"] or any(mark.kind(w) is None for w in t["key"].split("|"))): say(f"a broken key «{t['key']}»")
        if not ask and mark.weak(t["key"]): say(f"a weak key «{t['key']}»")
        if t["thing"] and not c.execute("select 1 from art where title = ?", (t["thing"],)).fetchone(): say(f"no article is titled «{t['thing']}»")
        if not t["thing"] and not ask: say("no thing")
        if t["concept"] and t["concept"] not in concepts: say(f"no concept «{t['concept']}»")
        if not t["concept"] and not ask: say("no concept")
        for k, (f, slots) in enumerate(zip(t["from"], (("thing", "answer"), ("concept",)))):
            o = origin(f)
            if o is None: say(f"«{f}» is not a place a thing or a concept comes from")
            elif o != "current":
                if o[0] >= i or o[0] < 0: say(f"«{f}» points at no earlier turn")
                elif FROM.match(f).group(1) not in slots: say(f"«{f}» stands in the wrong column")
                elif k == 1 and d[o[0]]["concept"] != t["concept"]: say(f"the concept is said to be that of the turn {o[0] + 1}, and it is another")
                elif k == 0 and FROM.match(f).group(1) == "thing" and d[o[0]]["thing"] != t["thing"]: say(f"the thing is said to be that of the turn {o[0] + 1}, and it is another")
        if i == 0 and t["from"] != ("here", "here"): say("the first turn leans on nothing")
        if not t["full"] and not ask: say("no question in full")
    return bad
def sort(t):                                         # what a turn leans on, in a word
    a, b = t["from"]; return "asks back" if t["key"] == "?" else "alone" if (a, b) == ("here", "here") else "the concept before" if a == "here" else ("the thing before" if a.startswith("thing") else "the answer before") + ("" if b == "here" else " and the concept")
def check(store, paths):
    c = sqlite3.connect(os.path.join(store, "kb.sqlite")); concepts = {r[0] for r in c.execute("select name from concept")}; n = 0
    for path in paths:
        D = read(path); bad = [x for d in D for x in wrong(d, c, concepts)]; n += len(bad); by = collections.Counter(sort(t) for d in D for i, t in enumerate(d) if i)
        print(f"{path}: {len(D)} dialogs, {sum(len(d) for d in D)} turns; later turns: " + ", ".join(f"{k} {v}" for k, v in by.most_common()) + f"; wrong lines: {len(bad)}")
        for x in bad: print("  " + x)
    return n
if __name__ == "__main__":
    if len(sys.argv) < 4: sys.exit(__doc__ or "usage: dialogs.py check data/kb NOTEBOOK ...")
    if sys.argv[1] == "check": sys.exit(1 if check(sys.argv[2], sys.argv[3:]) else 0)
    store, path, stage, out = sys.argv[1:5]; c = sqlite3.connect(os.path.join(store, "kb.sqlite")); concepts = dict(c.execute("select name, shape from concept"))
    if check(store, [path]): sys.exit("the notebook is wrong: no events are written")
    sid = lambda t: c.execute("select sid from art where title = ?", (t,)).fetchone()[0] if t else None; name = os.path.splitext(os.path.basename(path))[0]
    with open(out, "w", encoding="utf-8") as o:
        for k, d in enumerate(read(path)):
            turns = [{"q": t["q"], "key": t["key"], "subject": sid(t["thing"]), "concept": t["concept"] or None, "shape": concepts.get(t["concept"]),
                      "from": {"subject": origin(t["from"][0]), "concept": origin(t["from"][1])}, "full": t["full"] or None} for t in d]
            h = hashlib.blake2b("\n".join("\t".join([t["q"], t["key"], t["thing"], t["concept"], *t["from"]]) for t in d).encode("utf-8"), digest_size=6).hexdigest()      # a dialog is named by its lines: taking one out of the notebook renames no other, a changed one is a new dialog
            o.write(json.dumps({"id": f"dialog:{name}/{h}", "op": "assert", "origin": {"source": "teacher", "doc": os.path.basename(path)},
                                "record": {"type": "dialog", "stage": stage, "dialog": f"{name}/{h}", "turns": turns}}, ensure_ascii=False) + "\n")
    print(f"{out}: {k + 1} dialogs of the stage {stage}")
