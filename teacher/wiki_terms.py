# wiki_terms.py - a tool of the teacher, step 5 of the order of the work (docs/lang.md): the periods a card SAYS.
# A card of the encyclopedia names the offices of a person, each with the day it began and the day it ended:
#     посада = 2-й Президент України | початок терміну = 19 липня 1994 | кінець терміну = 23 січня 2005
#     титул 2 = Прем'єр-міністр України | періодпочаток 2 = 13 жовтня 1992 | періодкінець 2 = 21 вересня 1993
# Each becomes one claim of the template (kb/typed.py) with its period: the person holds the office, valid from .. to.
# The parsing is done HERE; the model takes a typed claim. What a card does not say is not said: a bound that is
# missing or cannot be read as a date is left out (not known), and an office with no bound read gives no claim.
# A day is as exact as the card writes it ("1986" stays a year). "to" is the day the card gives as the end; a word
# that says the office still lasts gives "open". The months and those words are constants of the grammar (lang/uk).
# The office is the thing of the store with exactly that title when there is one (so the question "who held it then"
# has a thing to ask of), else its words.
# A person may hold several offices at once: the concept takes many values; WHEN each held is what its period says.
# usage: python3 -I teacher/wiki_terms.py data/kb OUT.jsonl        the events
#        python3 -I teacher/wiki_terms.py data/kb OUT.jsonl show   and 40 cards beside what was read from them
import sys, os, re, json, sqlite3, random, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "kb"))
import wiki
from typed import event, OPEN
G = {}
for l in open(os.path.join(HERE, "..", "lang", "uk", "grammar.jsonl"), encoding="utf-8"): G.update(json.loads(l))
MONTH = G["months"]; STILL = set(G["still"]); CONCEPT = "посада"; BY = "teacher/wiki_terms.py"
FAMILIES = (("посада", "початок терміну", "кінець терміну"), ("титул", "періодпочаток", "періодкінець"), ("посада", "початок повноважень", "закінчення повноважень"))
def date(v):                                         # what a card writes for a day -> "1994-07-19" | "1994-07" | "1994" | "open" | None (not read)
    v = re.sub(r"\[\[|\]\]|\{\{[^}]*\}\}|<[^>]*>|\([^)]*\)", " ", v).strip().lower(); v = re.sub(r"\s*(року|рік|рр\.?|р\.?)$", "", v).strip(" .")
    if v in STILL: return OPEN
    m = re.fullmatch(r"(\d{1,2})\s+([^\W\d]+)\s+(\d{3,4})", v)
    if m and m.group(2) in MONTH and 1 <= int(m.group(1)) <= 31: return f"{int(m.group(3)):04d}-{MONTH[m.group(2)]:02d}-{int(m.group(1)):02d}"
    m = re.fullmatch(r"(\d{1,2})\.(\d{1,2})\.(\d{3,4})", v)
    if m and 1 <= int(m.group(2)) <= 12 and 1 <= int(m.group(1)) <= 31: return f"{int(m.group(3)):04d}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"
    m = re.fullmatch(r"([^\W\d]+)\s+(\d{3,4})", v)
    if m and m.group(1) in MONTH: return f"{int(m.group(2)):04d}-{MONTH[m.group(1)]:02d}"
    m = re.fullmatch(r"(\d{3,4})", v)
    return f"{int(m.group(1)):04d}" if m else None
def office(v):                                       # the office as the card names it, without its number in the row ("2-й"), a flag code before it, and marks of the page
    v = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", v); v = re.sub(r"\{\{[^}]*\}\}|<[^>]*>|'{2,}", " ", v); v = re.sub(r"^\s*[A-Z]{2,3}\s+", "", v)
    v = re.sub(r"^\s*\d+[-–]?(?:й|ий|а|я|ша|та|тя|ма|га|ї)?\s+", "", v); v = re.sub(r"\s+", " ", v).strip(" ,;:.")
    return v if v and len(v) <= 200 and not re.search(r"[\[\]{}|=<>]", v) else None
def terms(rows):                                     # the fields of one card -> [(the office, from, to, the three values as written)]
    f = {k.strip(): v for k, v in rows}; out = {}
    for name, a, b in FAMILIES:
        for k in f:
            m = re.fullmatch(re.escape(name) + r"\s*(\d*)", k)
            if not m: continue
            n = m.group(1); o = office(f[k]); ra = next((f[x] for x in (a + n, a + " " + n) if x.strip() in f), "") if n else f.get(a, ""); rb = next((f[x] for x in (b + n, b + " " + n) if x.strip() in f), "") if n else f.get(b, "")
            fr = date(ra) if ra else None; to = date(rb) if rb else None
            if fr == OPEN: fr = None
            if not o: out.setdefault(("", k), ("no office read", f[k], ra, rb)); continue
            if fr is None and to is None: out.setdefault(("", k), ("no day read", f[k], ra, rb)); continue
            if fr and to and to != OPEN and to < fr and not (to.startswith(fr) or fr.startswith(to)): out.setdefault(("", k), ("the end before the beginning", f[k], ra, rb)); continue
            out.setdefault((o, fr, to), (o, fr, to, (f[k], ra, rb)))
    return list(out.values())
def selftest():
    assert [date(x) for x in ("19 липня 1994", "22 вересня 2008 року", "1986", "1623 рік", "07.03.1849", "травень 1906", "[[13 жовтня]] [[1992]]", "донині", "7 липня", "невідомо", "")] == ["1994-07-19", "2008-09-22", "1986", "1623", "1849-03-07", "1906-05", "1992-10-13", "open", None, None, None]
    assert office("2-й Президент України") == "Президент України" and office("UKR 2-й Прем'єр-міністр України") == "Прем'єр-міністр України" and office("[[Король Польщі|король]]") == "король" and office("{{x}}") is None
    t = terms([("посада", "2-й Президент України"), ("початок терміну", "19 липня 1994"), ("кінець терміну", "23 січня 2005"), ("початок повноважень", "19 липня 1994"), ("закінчення повноважень", "23 січня 2005"), ("титул 2", "Прем'єр-міністр України"), ("періодпочаток 2", "13 жовтня 1992"), ("періодкінець 2", "21 вересня 1993"), ("титул 3", "директор"), ("посада4", "міністр"), ("початок терміну4", "2001"), ("кінець терміну4", "1999")])
    assert [x[:3] for x in t] == [("Президент України", "1994-07-19", "2005-01-23"), ("no day read", "директор", ""), ("the end before the beginning", "міністр", "2001"), ("Прем'єр-міністр України", "1992-10-13", "1993-09-21")] or sorted(str(x[:3]) for x in t) == sorted(str(x) for x in [("Президент України", "1994-07-19", "2005-01-23"), ("no day read", "директор", ""), ("the end before the beginning", "міністр", "2001"), ("Прем'єр-міністр України", "1992-10-13", "1993-09-21")]), t
    print("wiki_terms: the periods of a card are read")
if __name__ == "__main__":
    if len(sys.argv) < 3: selftest(); sys.exit()
    d, path = sys.argv[1], sys.argv[2]; c = wiki.desk(d); arts = {a: (sid, t) for a, sid, t in c.execute("select id, sid, title from m.art")}; bytitle = {t: sid for sid, t in arts.values()}
    n = collections.Counter(); shown = []; cur = None; rows = []; fo = open(path, "w", encoding="utf-8")
    if not c.execute("select 1 from m.concept where name = ?", (CONCEPT,)).fetchone(): fo.write(event(f"{wiki.SOURCE}/concept/{CONCEPT}", wiki.SOURCE, {"type": "concept", "concept": CONCEPT, "kind": "name", "many": True}, by=BY, ver="1"))      # the textbook may know the concept already
    def card(a, rows):
        if a not in arts: return
        sid = arts[a][0]; k = 0
        for t in terms(rows):
            if len(t) == 4 and isinstance(t[3], tuple):
                o, fr, to, raw = t; k += 1; n["claims"] += 1; n["the office is a thing"] += o in bytitle; n["a bound not known"] += fr is None or to is None; n["still lasts"] += to == OPEN
                valid = {**({"from": fr} if fr else {}), **({"to": to} if to else {})}
                fo.write(event(f"{sid}/card/{CONCEPT}/{k}", wiki.SOURCE, {"type": "claim", "thing": sid, "concept": CONCEPT, "value": {"thing": bytitle[o]} if o in bytitle and bytitle[o] != sid else {"text": o}, "key": o, "said": " | ".join(raw)[:400].replace("\n", " ").replace("\t", " "), "witness": "card", "stage": "terms", "valid": valid}, by=BY, ver="1"))
                shown.append((arts[a][1], raw, o, valid))
            else: n[t[0]] += 1; shown.append((arts[a][1], t[1:], t[0], None))
        n["cards with an office"] += bool(k)
    for a, f, v in c.execute("select art, field, val from box where art in (select distinct art from box where field like 'посада%' or field like 'титул%') order by art"):
        if a != cur:
            if cur is not None: card(cur, rows)
            cur = a; rows = []
        rows.append((f, v))
    if cur is not None: card(cur, rows)
    fo.close(); print(f"{path}: " + "; ".join(f"{k} {v}" for k, v in n.most_common()))
    if "show" in sys.argv:
        random.seed(5)
        for t, raw, o, valid in random.sample(shown, 40): print(f"  {t[:34]:34s} | {' | '.join(x[:32] for x in raw):70s} -> {o[:40]} {json.dumps(valid, ensure_ascii=False) if valid else ''}")
