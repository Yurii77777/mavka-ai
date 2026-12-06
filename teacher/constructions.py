# constructions.py - the table of constructions of the language -> construction events of the template (kb/typed.py).
#
# A construction is a run of words with one place (*) for a thing - a name, or another construction - and the bonds
# that lead from that thing to the thing the whole run means: "автора *" - автор; "країни де народився *" - місце
# народження, then країна. The model does not know the language: it lays the runs of the teacher over a question and
# follows the bonds (kb/compose.py). The table is general knowledge of the language, never fitted to exam questions.
# A noun of a class before a name ("фільму *", "міста *") is a run with no bond: it means the very thing named, and may
# say what the thing is (person, place, work, body): that tells namesakes apart.
# With it may stand the noun of the class in its dictionary form ("work:роман"): the model compares it with the word in
# the brackets of a title ("Повія (роман)"). A run may stand twice: with a bond, and as a noun of a class.
# A line: the run <tab> the bonds, divided by " > ", or "-" for none [<tab> what the thing is[:the noun of the class]]; "#" begins a note.
#
# usage: python3 -I teacher/constructions.py teacher/constructions.tsv uk OUT.jsonl [data/kb]    (with a store: the bonds are checked)
import sys, os, re, json, sqlite3
def read(path):
    out = {}; bad = []
    for n, l in enumerate(open(path, encoding="utf-8"), 1):
        l = l.rstrip("\n")
        if l.startswith("#") or not l.strip(): continue
        p = [x.strip() for x in l.split("\t")]; w = p[0].split() if p else []
        if len(p) not in (2, 3) or w.count("*") != 1 or len(w) < 2 or any(x != x.lower() or not (x == "*" or re.fullmatch(r"[\w'’-]+", x)) for x in w): bad.append(f"line {n}: a run of words in small letters with one *, a tab, the bonds"); continue
        kd, _, cls = (p[2] if len(p) == 3 else "").partition(":")
        e = ([] if p[1] == "-" else [x.strip() for x in p[1].split(">")], [x.strip() for x in kd.split(",")] if kd else [], cls.strip() or None); k = (" ".join(w), p[1])
        if any(x not in ("person", "place", "work", "body") for x in e[1]) or (e[2] and e[0]): bad.append(f"line {n}: the thing is one of: person, place, work, body; the noun of a class stands only where there is no bond"); continue
        if k in out and out[k] != e: bad.append(f"line {n}: «{k[0]}» is said twice with the same bonds"); continue
        out[k] = e
    return out, bad
if __name__ == "__main__":
    if len(sys.argv) < 4: sys.exit(__doc__ or "usage: see the head of the file")
    path, lang, dst = sys.argv[1:4]; T, bad = read(path)
    if len(sys.argv) > 4:
        known = {r[0] for r in sqlite3.connect(os.path.join(sys.argv[4], "kb.sqlite")).execute("select name from concept")}
        bad += [f"«{k}»: there is no concept «{f}»" for (k, _), e in T.items() for f in e[0] if f not in known]
    if bad: sys.exit(f"{path}: {len(bad)} wrong lines; the first: " + "; ".join(bad[:5]))
    with open(dst, "w", encoding="utf-8") as o:
        for (k, b), e in T.items():                  # a run with a bond is named by its words; a noun of a class also by what it says, so that a changed saying is a new event
            name = f"construction:{lang}:{k}" if e[0] else f"construction:{lang}:{k}|-|{','.join(e[1])}:{e[2] or ''}"
            o.write(json.dumps({"id": name, "op": "assert", "origin": {"source": "teacher", "doc": os.path.basename(path)}, "record": {"type": "construction", "lang": lang, "match": k.split(), "emit": e[0], **({"is": e[1]} if e[1] else {}), **({"class": e[2]} if e[2] else {})}}, ensure_ascii=False) + "\n")
    print(f"{dst}: {len(T)} constructions")
