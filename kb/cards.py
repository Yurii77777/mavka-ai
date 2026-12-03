# cards.py - the card index, as in a library: one pass over the first lines of every article pulls out ready facts.
# A card is (article, what, value): born, died, born_at, author, capital; and capital_of for the article of the city.
# These facts are read once, when the knowledge is indexed, not guessed again at every question.
# usage: python3 -I kb/cards.py data/kb data/tok.json
import sys, os, re, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import stem
from kb import KB
kb = KB(sys.argv[1], sys.argv[2]); c = kb.c; t0 = time.time()
c.executescript("drop table if exists card; create table card(art integer, what text, val text);")
CAP = r"[А-ЯІЇЄҐ][а-яіїєґ'\-]+"
LIFE = re.compile(r"\(([^()]*?)(\d{3,4})([^()]*?)\s[—–-]\s([^()]*?)(\d{3,4})[^()]*\)")
BORN = re.compile(r"\((?:нар\.|народ\w+)?[^()—–]*?(\d{4})([^()—–]*)\)")
WORK = re.compile(r"^«([^»]{2,60})»[^.]{0,80}?[—–] [^.]{0,80}?(роман|повість|поема|п'єса|драма|оповідання|новела|комедія|трагедія|казка|опера|балет|вірш|твір|книга|збірка|картина|фільм|кінофільм|симфонія|байка|трактат|праця|літопис)[^.]{0,120}?(" + CAP + r")\s+(" + CAP + ")")
CAPITAL = re.compile(r"[Сс]толиця\s*(?:—|–|-|:)\s*(?:місто\s+)?(" + CAP + ")")
PLACE = re.compile(r"(?:с\.|м\.|село|місто|містечко|смт|хутір)\s*(" + CAP + r")|,\s*(" + CAP + ")")
BODY_B = re.compile(r"[Нн]ароди(?:вся|лася|лась)\s[^.()]{0,45}?(\d{4})(?:\s*(?:року|р\.))?([^.]{0,80})")
BODY_D = re.compile(r"(?:[Пп]омер(?:ла)?|[Зз]агинув|[Зз]агинула)\s[^.()]{0,45}?(\d{4})")
AT = re.compile(r"\b(?:в|у)\s+(?:селі|місті|містечку|с\.|м\.|смт|хуторі)\s*(" + CAP + ")")
CAPOF = re.compile(r"[—–]\s+[^.]{0,40}?столиц[яю]\s([^.]{0,90})")
rows = []; n = 0
for a, title, p0, npass in c.execute("select id, title, p0, np from art").fetchall():
    sn = kb.sents(p0)
    if not sn: continue
    lead = sn[0]; n += 1; born = False
    m = LIFE.search(lead)
    if m and 0 < int(m.group(5)) - int(m.group(2)) < 110:
        rows += [(a, "born", m.group(2)), (a, "died", m.group(5))]; born = True
        pl = PLACE.search(m.group(3))
        if pl: rows.append((a, "born_at", pl.group(1) or pl.group(2)))
    else:
        m = BORN.search(lead)
        if m and 1000 < int(m.group(1)) < 2024:
            rows.append((a, "born", m.group(1))); born = True; pl = PLACE.search(m.group(2))
            if pl: rows.append((a, "born_at", pl.group(1) or pl.group(2)))
    if not born and re.match(r"^[^—–]{0,80}\(", lead) and len(title.split()) in (2, 3):     # the dates fell out of the first line: read the body
        body = " ".join(x for p in range(p0, p0 + min(npass, 30)) for x in kb.sents(p))
        m = BODY_B.search(body)
        if m:
            rows.append((a, "born", m.group(1))); pl = AT.search(m.group(2))
            if pl: rows.append((a, "born_at", pl.group(1)))
            d = BODY_D.search(body)
            if d and 0 < int(d.group(1)) - int(m.group(1)) < 110: rows.append((a, "died", d.group(1)))
    m = WORK.match(lead)
    if m: rows += [(a, "author", m.group(4)), (a, "genre", stem(m.group(2)))]
    if len(title.split()) <= 2:
        m = CAPITAL.search(" ".join(x for p in range(p0, p0 + min(npass, 4)) for x in kb.sents(p))[:3000])
        if m and stem(m.group(1)) != stem(title.split()[0]): rows.append((a, "capital", m.group(1)))
        m = CAPOF.search(lead)
        if m:
            for i, w in enumerate(re.findall(CAP, m.group(1))[:4]): rows.append((a, "capital_of", f"{stem(w)} {i}"))
c.executemany("insert into card values (?,?,?)", rows); c.execute("create index card_art on card(art)"); c.execute("create index card_val on card(what, val)"); c.commit()
print(f"cards: {n} articles read, {len(rows)} facts in {time.time()-t0:.0f} s: " + ", ".join(f"{w} {k}" for w, k in c.execute("select what, count(*) from card group by what")))
