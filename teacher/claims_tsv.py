# claims_tsv.py - a tool of the teacher: a table written by hand (or taken from another source) -> events (kb/typed.py).
# A line of the table: thing, concept, value, + or -, with a TAB between them (see teacher/teacher.tsv).
#   thing     the exact title of a thing of the store
#   concept   a concept the store knows, or "це" - a word that tells the thing from its namesakes
#   value     for a year or a number: digits; for a name: words (the book of names of the store finds the thing); for "це": one word
#   + or -    "+" it is so; "-" it is not so
# The claims are said by the witness WHO in the stage "WHO:file". The witness "teacher" is the teacher's own word and is
# certain. Another witness is a new source: it is declared here, with its origin (by default its own name) and, when
# the teacher knows it, its reliability; without one the model weighs it against the reference when it is poured.
# usage: python3 -I teacher/claims_tsv.py data/kb data/tok.json teacher teacher/teacher.tsv data/events/teacher/teacher.jsonl
#        python3 -I teacher/claims_tsv.py data/kb data/tok.json demo teacher/source-demo.tsv data/events/demo/demo.jsonl [ORIGIN [P]]
import sys, os, re, sqlite3
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kb"))
from common import stems
from typed import event, IS
import graph as G
d, tokp, who, path, out = sys.argv[1:6]; stage = who + ":" + os.path.basename(path); BY = "teacher/claims_tsv.py"
c = sqlite3.connect("file:" + os.path.abspath(d) + "/kb.sqlite?mode=ro", uri=True); g = sqlite3.connect("file:" + os.path.abspath(d) + "/graph.sqlite?mode=ro", uri=True)
nm = G.Names(d); shape = dict(c.execute("select name, shape from concept")); rows = []
if who not in ("teacher", "experience") and not g.execute("select 1 from source where who = ?", (who,)).fetchone():
    w = {"type": "witness", "witness": who, "of": sys.argv[6] if len(sys.argv) > 6 else who}
    if len(sys.argv) > 7: w["p"] = float(sys.argv[7])
    rows.append(event(f"{who}/witness", who, w, by=BY, ver="1"))
for n, l in enumerate(open(path, encoding="utf-8"), 1):
    if not l.strip() or l.startswith("#"): continue
    p = [x.strip() for x in l.rstrip("\n").split("\t")]; bad = lambda why: sys.exit(f"{path}, line {n}: {why}\n  {l.rstrip()}\nnothing was written")
    if len(p) != 4: bad(f"4 columns are needed (thing, concept, value, + or -), {len(p)} found")
    title, concept, val, sg = p; r = c.execute("select id, sid from art where title = ?", (title,)).fetchone()
    if not r: bad(f"there is no thing with the title «{title}» (the title must be exact)")
    if concept != IS and concept not in shape: bad(f"the store knows no concept «{concept}», and it is not «{IS}»")
    if sg not in ("+", "-"): bad(f"the last column is «+» (it is so) or «-» (it is not so), found «{sg}»")
    if not val: bad("the value is empty")
    a, t = r
    if concept == IS:
        st = stems(val)
        if len(st) != 1: bad(f"a mark is one word, found «{val}»")
        v = {"text": st[0]}; key = st[0]
    elif shape[concept] in ("year", "num"):
        key = re.sub(r"[\s ]", "", val); v = {"text": key}
        if not re.fullmatch(r"\d+(?:[.,]\d+)?", key): bad(f"the concept «{concept}» takes a number, found «{val}»")
    else:
        b, _ = nm.thing(a, val, val); key = val; v = {"thing": c.execute("select sid from art where id = ?", (b,)).fetchone()[0]} if b is not None else {"text": val}
    rec = {"type": "claim", "thing": t, "concept": concept, "value": v, "key": key, "witness": who, "sign": 1 if sg == "+" else -1, "stage": stage}
    if concept != IS: rec["said"] = val
    rows.append(event(f"{stage}/{t}/{concept}/{key}", who, rec, doc=os.path.basename(path), at=str(n), by=BY, ver="1"))
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); open(out, "w", encoding="utf-8").write("".join(rows))
print(f"{out}: {len(rows)} events of the stage {stage}")
