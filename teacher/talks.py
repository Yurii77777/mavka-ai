# talks.py - a notebook of talks -> talk events of the template (kb/typed.py).
# A talk is said in a user's own words; after every turn the teacher writes what holds (docs/talk.md). A line of the
# notebook is one talk: {"dialog": its name, "about": a note, "turns": [{"say", "kind", "tags", "state", "key", "by"}]}.
# A talk of an examination is never poured.
# usage: python3 -I teacher/talks.py NOTEBOOK.jsonl STAGE OUT.jsonl
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kb"))
import typed
if __name__ == "__main__":
    nb, stage, out = sys.argv[1:4]; n = 0
    with open(out, "w", encoding="utf-8") as fo:
        for l in open(nb, encoding="utf-8"):
            if not l.strip(): continue
            d = json.loads(l); e = typed.event(f"talk/{stage}/{d['dialog']}", "teacher", {"type": "talk", "stage": stage, "talk": d["dialog"], "about": d["about"], "turns": d["turns"]}, doc=os.path.basename(nb), by="teacher/talks.py", ver="1")
            bad = typed.check(json.loads(e))
            if bad: sys.exit(f"{d['dialog']}: {bad}")
            fo.write(e); n += 1
    print(f"{out}: {n} talks of the stage {stage}")
