# compositions.py - a notebook of nested questions -> composition events of the template (kb/typed.py), and its check.
#
# A nested question asks of a thing it does not name: "Де народився батько автора «Кобзаря»?" names the book; the author
# and his father must be found first, one bond after another. The teacher writes such questions with the whole chain,
# so that the model can be taught which reading is meant and judged step by step (kb/compose.py).
# A line is a question; a line that begins with "#" is a note:
#
#   question <tab> key <tab> kind <tab> anchor <tab> chain [<tab> talk]
#
#   key      as in any question file (kb/mark.py)
#   kind     chain        the answer needs two or three bonds, one after another
#            flat         one bond answers it: a control (a question with a relational word that is still one step)
#            unsupported  it needs what a chain of bonds cannot give: a join of two conditions, counting, comparing,
#                         the first or the largest, a condition of time. Anchor and chain may be empty.
#   anchor   the title of the article of the thing the question names (the innermost name), as the store has it
#   chain    the bonds from the anchor outwards, divided by " > ": concept=Title, where Title is the article of the
#            thing the bond leads to. The last bond may be a concept alone when the answer is a year, a number or a word.
#            "автор=Шевченко Тарас Григорович > батько=Шевченко Григорій Іванович > місце народження"
#
#   talk     (an exam only) the same chain as a man would ask it step by step, the questions divided by " | ", one for
#            every bond: "Хто написав «Кобзар»? | А хто його батько? | А де він народився?". A control of the exam.
#
# The model is never shown the chain at an exam. A notebook of an exam is never poured.
#
# usage: python3 -I teacher/compositions.py check data/kb NOTEBOOK [NOTEBOOK ...]     what is wrong, what the notebooks hold
#        python3 -I teacher/compositions.py data/kb NOTEBOOK STAGE OUT.jsonl          the events, lessons of the stage
import sys, os, json, sqlite3, collections, hashlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kb"))
import mark
KINDS = ("chain", "flat", "unsupported"); DEEP = 3
def read(path):                                      # -> [{"line", "q", "key", "kind", "anchor", "steps": [(concept, title or None)], "cols"}]
    out = []
    for n, l in enumerate(open(path, encoding="utf-8"), 1):
        l = l.rstrip("\n")
        if l.startswith("#") or not l.strip(): continue
        p = [x.strip() for x in l.split("\t")] + [""] * 6
        st = [tuple((x.split("=", 1) + [None])[:2]) for x in (y.strip() for y in p[4].split(">")) if x]
        out.append({"line": n, "q": p[0], "key": p[1], "kind": p[2], "anchor": p[3], "steps": [(a.strip(), b.strip() if b else None) for a, b in st], "hopq": [x.strip() for x in p[5].split("|")] if p[5] else None, "cols": len(l.split("\t"))})
    return out
def wrong(t, c, concepts):                           # a question -> what is wrong in it
    bad = []; say = lambda x: bad.append(f"line {t['line']}: {x}"); has = lambda title: c.execute("select 1 from art where title = ?", (title,)).fetchone()
    if t["cols"] not in (5, 6): say(f"{t['cols']} columns, 5 or 6 are wanted")
    if t["hopq"] and len(t["hopq"]) != len(t["steps"]): say(f"the talk has {len(t['hopq'])} questions, the chain {len(t['steps'])} bonds")
    if not t["q"]: say("no question")
    if not t["key"] or any(mark.kind(w) is None for w in t["key"].split("|")): say(f"the key «{t['key']}» is no key of kb/mark.py")
    if t["kind"] not in KINDS: say(f"the kind is one of: {', '.join(KINDS)}"); return bad
    if t["kind"] == "unsupported": return bad
    if not t["anchor"] or not has(t["anchor"]): say(f"there is no article «{t['anchor']}»")
    n = len(t["steps"])
    if t["kind"] == "flat" and n != 1 or t["kind"] == "chain" and not 2 <= n <= DEEP: say(f"a flat question has one bond, a chain two to {DEEP}; here {n}")
    for i, (f, v) in enumerate(t["steps"]):
        if f not in concepts: say(f"there is no concept «{f}»")
        if v is None and i < n - 1: say(f"the bond «{f}» is not the last: say the thing it leads to (concept=Title)")
        if v is not None and not has(v): say(f"there is no article «{v}»")
    return bad
def record(t, stage):
    r = {"type": "composition", "stage": stage, "q": t["q"], "reading": t["kind"], "key": t["key"]}
    if t["kind"] != "unsupported": r["anchor"] = t["anchor"]; r["steps"] = [{"concept": f, **({"thing": v} if v else {})} for f, v in t["steps"]]
    return r
if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 3 and a[0] == "check":
        c = sqlite3.connect(os.path.join(a[1], "kb.sqlite")); concepts = {r[0] for r in c.execute("select name from concept")}
        for path in a[2:]:
            T = read(path); bad = [b for t in T for b in wrong(t, c, concepts)]; seen = collections.Counter(t["q"] for t in T)
            bad += [f"the question is written twice: {q}" for q, n in seen.items() if n > 1]
            for b in bad[:60]: print(f"{path}: {b}")
            k = collections.Counter(t["kind"] if t["kind"] != "chain" else f"chain of {len(t['steps'])}" for t in T)
            print(f"{path}: {len(T)} questions; " + ", ".join(f"{x} {n}" for x, n in sorted(k.items())) + f"; wrong lines: {len(bad)}")
    elif len(a) == 4:
        d, path, stage, out = a; c = sqlite3.connect(os.path.join(d, "kb.sqlite")); concepts = {r[0] for r in c.execute("select name from concept")}
        T = read(path); bad = [b for t in T for b in wrong(t, c, concepts)]
        if bad: sys.exit(f"{path}: {len(bad)} wrong lines, the first: {bad[0]}")
        name = os.path.splitext(os.path.basename(path))[0]
        with open(out, "w", encoding="utf-8") as o:
            for t in T:
                r = record(t, stage); tid = lambda title: c.execute("select sid from art where title = ?", (title,)).fetchone()[0]
                if "anchor" in r: r["anchor"] = tid(r["anchor"]); r["steps"] = [{**s_, **({"thing": tid(s_["thing"])} if "thing" in s_ else {})} for s_ in r["steps"]]
                h = hashlib.blake2b(json.dumps(r, ensure_ascii=False, sort_keys=True).encode("utf-8"), digest_size=6).hexdigest()
                o.write(json.dumps({"id": f"composition:{name}/{h}", "op": "assert", "origin": {"source": "teacher", "doc": os.path.basename(path)}, "record": r}, ensure_ascii=False) + "\n")
        print(f"{out}: {len(T)} questions of the stage {stage}")
    else: print(__doc__ or "usage: see the head of the file")
