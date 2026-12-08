# OLD, kept and not used: the stack (kb/compose.py) does this now, by constructions the teacher wrote and a learned choice.
# This file cuts a question by patterns of Ukrainian words written by hand; it was moved out of the core, which knows no language (docs/lang.md).
# think.py - links between facts. The reader (kb.py) finds one fact; here a question that needs several facts is cut into
# steps, every step is an ordinary question to the reader, and the steps are joined: a walk along the cards or a sum.
#   a walk     "Яка столиця країни, де народився Ейнштейн?"  Ейнштейн -> born in Ульм -> its country Німеччина -> its capital
#   a sum      "Скільки років прожив Шевченко?"              the year of death minus the year of birth
#   a contest  "Що вище: Говерла чи Еверест?"                the same question to both, the numbers are compared
# Nothing is learned and nothing is guessed: the answer shows its steps, and it is as sure as its weakest step.
# usage: python3 -I old/think.py data/kb data/tok.json [questions.tsv | "question" ...]
import sys, os, re
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kb"))
from common import stems, stem, WORD
import mark
RANK = {"sure": 2, "doubt": 1, "none": 0}
PERSON = set(stems("людина письменник письменниця поет поетеса автор авторка режисер вчений композитор художник винахідник президент"))
UP = ("область", "район", "регіон", "країна")       # the concepts that lead from a place to the larger place
CONTEST = (("старш", "Коли народився {}?", min, "рік народження"), ("молодш", "Коли народився {}?", max, "рік народження"),
           ("народи\\w+ раніше", "Коли народився {}?", min, "рік народження"), ("народи\\w+ пізніше", "Коли народився {}?", max, "рік народження"),
           ("помер\\w* раніше", "Коли помер {}?", min, "рік смерті"), ("помер\\w* пізніше", "Коли помер {}?", max, "рік смерті"),
           ("вищ", "Яка висота {}?", max, "висота"), ("нижч", "Яка висота {}?", min, "висота"), ("довш", "Яка довжина {}?", max, "довжина"),
           ("коротш", "Яка довжина {}?", min, "довжина"), ("більш", "Яка площа {}?", max, "площа"), ("менш", "Яка площа {}?", min, "площа"))
def num(x):
    m = re.search(r"\d[\d  ]*(?:[.,]\d+)?", str(x)); return float(m.group(0).replace(" ", "").replace(" ", "").replace(",", ".")) if m else None
class Think:
    def __init__(s, kb): s.kb = kb
    def ask(s, q, steps):                               # one step: a question to the reader; None when the reader does not know
        r = s.kb.answer(q)
        if not r or r["level"] == "none": steps.append((q, None, "none")); return None
        k = r["key"] if r["kind"] in ("year", "num") or r.get("bond") else s.kb.lemma(r["forms"])
        steps.append((q, k, r["level"])); return k, r
    def full(s, k, r):                                  # "Шевченка" in "... Тараса Шевченка ..." -> "Тараса Шевченка": a surname alone has namesakes
        if " " in k or r.get("bond"): return k
        return f"{r['fore']} {r['key']}" if r.get("fore") else k      # the reader gives the name that stands before the answer (a word the teacher marked as a name)
    def article(s, name):
        fa = s.kb.focus([stem(w) for w in WORD.findall(name)]); return fa[0] if fa else None
    def up(s, name, want, steps):                       # walk from a place to the larger place until a bond names the wanted sort ("країна")
        w = stem(want)[:5]; seen = set(); a = s.article(name); g = s.kb.graph(); said = lambda b, key: s.kb.label(b) if b is not None else key
        for _ in range(4):
            if a is None or a in seen or g is None: return None
            seen.add(a); here = s.kb.label(a); rows = {f: (b, key) for f, b, key in g.execute("select concept, dst, key from edge where src = ? and concept != 'це' and p >= 0.5 order by p", (a,))}     # the most believed value of a concept
            for f, (b, key) in rows.items():
                if any(x[:5] == w for x in stems(f)): steps.append((f"{here}: {f}", said(b, key), "sure")); return said(b, key)
            u = next((u for u in UP if u in rows and rows[u][0] is not None), None)        # the larger place is a thing the bond leads to
            if u is None: return None
            steps.append((f"{here}: {u}", s.kb.label(rows[u][0]), "sure")); a = rows[u][0]
        return None
    def think(s, q):
        t = q.strip().rstrip("?").strip(); steps = []
        def out(text, key): lv = min((x[2] for x in steps), key=RANK.get); return {"reply": text, "key": str(key), "steps": steps, "level": lv}
        def dunno(): x = next(x for x in steps if x[1] is None); return {"reply": f"Не знаю: не змогла з'ясувати крок «{x[0]}»", "key": "", "steps": steps, "level": "none"}
        m = re.match(r"(?i)^скільки (?:років|літ) (?:прожив|прожила|жив|жила)\s+(.+)$", t)
        if m:                                           # a sum: two facts and a subtraction
            x = m.group(1); b = s.ask(f"Коли народився {x}?", steps); d = s.ask(f"Коли помер {x}?", steps)
            if not b or not d: return dunno()
            n = int(num(d[0]) - num(b[0]))
            if not 0 < n < 125: steps.append(("різниця років у межах людського життя", None, "none")); return dunno()
            return out(f"{x} — близько {n} років: від {b[0]} до {d[0]} року.", n)
        m = re.match(r"(?i)^(?:хто|що|як\w+ \w+)\s+(.+?)\s*[:,—–-]\s*(.+?)\s+(?:чи|або)\s+(.+)$", t) or re.match(r"(?i)^(?:хто|що)\s+(\w+(?: раніше| пізніше)?)\s+(.+?)\s+(?:чи|або)\s+(.+)$", t)
        if m:                                           # a contest: one question to both sides
            for pat, tpl, pick, name in CONTEST:
                if re.search(r"(?i)^" + pat, m.group(1).strip()):
                    a, b = m.group(2).strip(), m.group(3).strip(); ra = s.ask(tpl.format(a), steps); rb = s.ask(tpl.format(b), steps)
                    if not ra or not rb: return dunno()
                    va, vb = num(ra[0]), num(rb[0])
                    if va is None or vb is None or va == vb: steps.append(("порівняти два числа", None, "none")); return dunno()
                    win = a if pick(va, vb) == va else b; return out(f"{win}. {name[:1].upper() + name[1:]}: {a} — {ra[0]}, {b} — {rb[0]}.", win)
            return None
        m = re.match(r"(?i)^(.+?)\s+автор\w*\s+((?:\w+\s+)?«[^»]+»)$", t)
        if m:                                           # a walk: the work -> its author -> a fact about the author
            r = s.ask(f"Хто написав {m.group(2)}?", steps)
            if not r: return dunno()
            who = s.full(*r); steps[-1] = (steps[-1][0], who, steps[-1][2]); r2 = s.ask(f"{m.group(1)} {who}?", steps)
            if not r2: return dunno()
            return out(f"{r2[0]}. Автор — {who}.", r2[0])
        m = re.match(r"(?i)^(.+?)\s+(\w+),\s+(де|[ув] як(?:ій|ому)|який|яка|яке|що)\s+(.+)$", t)
        if m:                                           # a walk: the inner question first, its answer goes into the outer one
            head, noun, rel, clause = m.groups(); where = rel.lower()[0] in "дув"
            inner = f"Де {clause}?" if where else f"Хто {clause}?" if stem(noun) in PERSON else f"Яка {noun} {clause}?"
            r = s.ask(inner, steps)
            if not r: return dunno()
            e = s.full(*r)
            if where and stem(noun) not in PERSON:      # "країни, де ..." - the place found is a town: go up to its country
                e2 = s.up(e, noun, steps)
                if not e2: steps.append((f"{e}: {noun}", None, "none")); return dunno()
                e = e2
            r2 = s.ask(f"{head} {e}?", steps)
            if not r2: return dunno()
            return out(f"{r2[0]}.", r2[0])
        return None
def show(t):
    line = " → ".join(f"{a} = {b}" if b is not None else f"{a} = ?" for a, b, _ in t["steps"])
    return ("" if t["level"] != "doubt" else "Не впевнена. Схоже, що так: ") + t["reply"] + "\n  кроки: " + line
if __name__ == "__main__":
    from kb import KB
    kb = KB(sys.argv[1], sys.argv[2]); T = Think(kb)
    for a in sys.argv[3:]:
        if not a.endswith(".tsv"):
            t = T.think(a); print(f"? {a}\n  " + (show(t) if t else "це питання про один факт, не про зв'язок")); continue
        qs = [l.rstrip("\n").split("\t") for l in open(a, encoding="utf-8") if l.strip()]; n = {"sure": [0, 0], "doubt": [0, 0], "none": [0, 0]}; lines = []; plain = 0
        for q, g in qs:
            t = T.think(q) or {"reply": "", "key": "", "steps": [], "level": "none"}; ok = mark.right(t["key"], g)
            n[t["level"]][0] += 1; n[t["level"]][1] += ok; lines.append(f"  {'+' if ok else '-'}{t['level'][0]} {q} -> " + (show(t) if t["steps"] else "не розібрала питання"))
            r = kb.answer(q); plain += bool(r) and r["level"] != "none" and mark.right(r["key"], g)
        print(f"{a}: {len(qs)} questions that need several facts")
        print(f"  the reader alone (one fact): right {plain}/{len(qs)}")
        print(f"  with links: sure {n['sure'][0]} (right {n['sure'][1]}), in doubt {n['doubt'][0]} (right {n['doubt'][1]}), does not know {n['none'][0]}")
        print("\n".join(lines))
