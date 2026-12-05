# wiki_reader.py - a tool of the teacher: questions for the school of the reader, cut from the encyclopedia itself -> events "lesson".
#   years   "(1814 ... — 1861 ...)" in the first sentence of an article about a person -> "Коли народився X?", "Коли помер X?"
#   names   "«W» — роман ... Івана Франка" -> "Хто написав роман «W»?"
#   places  "Столиця — Y" in an article with a one-word title -> "Яка столиця X?"
# The text is read from the store of the model (it was poured there); the lessons go to the stage "reader".
# usage: python3 -I teacher/wiki_reader.py data/kb data/tok.json data/events/ukwiki/reader.jsonl [questions per kind=500]
import sys, os, re, random, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wiki
from common import stem
from typed import event
from kb import KB
d, tokp, out = sys.argv[1:4]; NQ = int(sys.argv[4]) if len(sys.argv) > 4 else 500
kb = KB(d, tokp); rnd = random.Random(3); t0 = time.time(); qs = {"year": [], "name": [], "any": []}
arts = kb.c.execute("select id, title, p0, np from art where np >= 6").fetchall(); rnd.shuffle(arts)
PAT = re.compile(r"(ович|евич|йович|івна|ївна|ич)$"); CAPW = r"[А-ЯІЇЄҐ][а-яіїєґ']+"
for a, title, p0, n in arts:
    if all(len(v) >= NQ for v in qs.values()): break
    sn = kb.sents(p0)
    if not sn: continue
    lead = sn[0]; w = title.split()
    if len(qs["year"]) < NQ and 2 <= len(w) <= 3 and "(" not in title:
        m = re.search(r"\(([^()]*?)(\d{4})([^()]*?)—([^()]*?)(\d{4})[^()]*\)", lead)
        if m and 1000 < int(m.group(2)) < int(m.group(5)) < 2024 and int(m.group(5)) - int(m.group(2)) < 105:
            name = f"{w[1]} {w[0]}" if len(w) == 3 and PAT.search(w[2]) else title
            qs["year"].append((f"Коли народився {name}?", m.group(2)) if rnd.random() < 0.5 else (f"Коли помер {name}?", m.group(5)))
    if len(qs["name"]) < NQ:
        m = re.match(r"^«([^»]{3,40})»[^.]{0,60}?— [^.]{0,60}?(роман|повість|поема|п'єса|драма|оповідання|новела|комедія|трагедія|казка)[^.]{0,100}?(" + CAPW + r")\s+(" + CAPW + ")", lead)
        if m: qs["name"].append((f"Хто написав {m.group(2).replace('поема', 'поему').replace('драма', 'драму').replace('новела', 'новелу').replace('комедія', 'комедію').replace('трагедія', 'трагедію').replace('казка', 'казку').replace('п' + chr(39) + 'єса', 'п' + chr(39) + 'єсу')} «{m.group(1)}»?", m.group(4)))
    if len(qs["any"]) < NQ and len(w) == 1:
        m = re.search(r"[Сс]толиця\s*(?:—|-|:)\s*(?:місто\s+)?(" + CAPW + ")", " ".join(s for p in range(p0, p0 + min(n, 3)) for s in kb.sents(p)))
        if m and stem(m.group(1)) != stem(title): qs["any"].append((f"Яка столиця {title}?", m.group(1)))
seen = set(); n = 0
with open(out, "w", encoding="utf-8") as fo:
    for kind, lst in qs.items():
        for q, key in lst:
            if q in seen: continue
            seen.add(q); n += 1; fo.write(event(f"reader/{q}", wiki.SOURCE, {"type": "lesson", "question": q, "key": key, "stage": "reader"}, by="teacher/wiki_reader.py", ver="1"))
print(f"{out}: {n} lessons of the stage reader: " + ", ".join(f"{k} {len(v)}" for k, v in qs.items()) + f"  [{time.time()-t0:.0f}s]")
