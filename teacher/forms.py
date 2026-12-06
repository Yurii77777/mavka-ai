# forms.py - a tool of the teacher: the table of forms of a language (teacher/forms.tsv) -> the events "form" (kb/typed.py).
# A form is a word that points at what was spoken of ("вона", "там") or asks for something ("де", "коли"). Which words
# these are, and what gender and number they agree with, the teacher of the language says; the model compares the marks.
# usage: python3 -I teacher/forms.py teacher/forms.tsv LANG OUT.jsonl
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kb"))
import typed
def read(path):                                      # -> {form: [reading, ...]}; a line that breaks the template stops the tool
    out = {}
    for n, l in enumerate(open(path, encoding="utf-8"), 1):
        if l.startswith("#") or not l.strip(): continue
        p = l.rstrip("\n").split("\t")
        if len(p) != 5: sys.exit(f"{path}, line {n}: 5 columns are wanted, {len(p)} found")
        f, use, target, g, num = (x.strip() for x in p); a = {}
        if g: a["gender"] = list(g)
        if num: a["number"] = num.split(",")
        r = {"use": use, "target": target, **({"agree": a} if a else {})}
        if r in out.setdefault(f, []): sys.exit(f"{path}, line {n}: the reading stands twice")
        out[f].append(r)
    return out
if __name__ == "__main__":
    if len(sys.argv) != 4: sys.exit(__doc__ or "usage: forms.py teacher/forms.tsv LANG OUT.jsonl")
    path, lang, out = sys.argv[1:]; F = read(path)
    with open(out, "w", encoding="utf-8") as o:
        for f, rd in F.items():
            e = typed.event(f"form:{lang}/{f}", "teacher", {"type": "form", "lang": lang, "surface": f, "readings": rd}, doc=os.path.basename(path)); why = typed.check(__import__("json").loads(e))
            if why: sys.exit(f"the form «{f}»: {why}")
            o.write(e)
    print(f"{out}: {len(F)} forms, {sum(len(v) for v in F.values())} readings")
