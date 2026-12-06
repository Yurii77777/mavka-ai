# wiki_leads.py - a tool of the teacher. What the first sentence of an article says in a typed way. People who write the encyclopedia put the dates of
# a life into templates: "{{ДН|27|8|1856}}" is the date of birth, "{{ДС|28|5|1916}}" the date of death. The cleaned text
# of the store lost them ("Іван Франко (, Нагуєвичі ..."), so they are read here from the raw dump.
# The other way people write them is the brackets after the name, with the day and the year as links:
# "Руаль Амундсен ([[16 липня]] [[1872]] - [[18 червня]] [[1928]]) - норвезький ...". The first linked date in the brackets
# is the field "(1)", the linked date after the dash is the field "(2)".
# After a date of the brackets, behind a comma, people write the place: "(3 липня 1883, Прага, Богемія - 3 червня 1924,
# Кірлінг)". What stands between that comma and the next one is the field "(1м)" for the first date and "(2м)" for the
# date after the dash. Here a date is a linked one, a typed template, or a plain "3 липня 1883".
# Which template or place speaks for which concept is said in the textbook (teacher/textbook.tsv): a field written as {{name}}, (1), (2).
# Output: table lead(art, field, val) - field is "{{name}}", "(1)", "(2)", "(1м)" or "(2м)"; val is what stands there.
# The table stands on the desk of the teacher (teacher/wiki.py, desk).
# usage: python3 -I teacher/wiki_leads.py data/kb data/wiki/ukwiki-raw.xml.bz2 teacher/textbook.tsv
import sys, os, re, bz2, html, time, sqlite3, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wiki
d, src, book = sys.argv[1:4]; t0 = time.time(); c = wiki.desk(d); ids = {t: a for a, t in c.execute("select id, title from art")}
PLACES = ("(1)", "(2)", "(1м)", "(2м)")
want = set()                                         # the templates the textbook names
for l in open(book, encoding="utf-8"):
    if l.strip() and not l.startswith("#"):
        fs = l.rstrip("\n").split("\t")[-1].split("|"); want.update(f[2:-2].strip().lower() for f in fs if f.startswith("{{") and f.endswith("}}")); want.update(f for f in fs if f in PLACES)
if not want: sys.exit("the textbook names no template of the first sentence (a field written as {{name}})")
TPL = re.compile(r"\{\{\s*([^|{}\n]{1,40})\|([^{}]*)\}\}"); rows = []; n = 0; seen = collections.Counter()
MONTH = "січня|лютого|березня|квітня|травня|червня|липня|серпня|вересня|жовтня|листопада|грудня"
PLAIN = re.compile(r"(?<![\d\x01])\d{1,2} (?:%s) \d{3,4}(?!\d)" % MONTH); AFTER = re.compile(r"[\x01\x02]\s*,\s*([^,;—–()\x01\x02]+)")
DATE = re.compile(r"\[\[(\d{1,2} (?:%s))(?:\|[^\]]*)?\]\],?\s*\[\[(\d{3,4})(?:\|[^\]]*)?\]\]" % MONTH)
def first(text):                                     # the first sentence: the first line that begins with the name in bold and stands in no template (a card has bold lines too)
    depth = 0; got = None
    for line in text.split("\n"):
        if got is not None:                          # a note in a template may break the sentence over lines: it goes on until the template is closed
            got.append(line); depth += line.count("{{") - line.count("}}")
            if depth <= 0 or len(got) > 30: return " ".join(got)
            continue
        if depth <= 0 and line.startswith("'''"):
            depth = line.count("{{") - line.count("}}")
            if depth <= 0: return line
            got = [line]; continue
        depth += line.count("{{") - line.count("}}")
    return " ".join(got) if got else None
def brackets(lead, typed=()):                        # the brackets before the dash of the definition -> the first linked date, the one after a dash, the place after each
    x = re.sub(r"<ref[^>]*/>|<ref.*?</ref>|<ref.*", "", lead[:4000]); dates = []
    x = DATE.sub(lambda m: dates.append(m.group(1) + " " + m.group(2)) or "\x01", x)
    x = TPL.sub(lambda m: "\x02" if m.group(1).strip().lower() in typed else m.group(0), x)      # a typed date is a date for the place after it, and no linked date
    while True:
        y = re.sub(r"\{\{[^{}]*\}\}", "", x)
        if y == x: break
        x = y
    x = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", x).replace("&nbsp;", " ").replace("\xa0", " "); depth = 0; n = 0; one = two = None; dash = num = False
    inner = None; at = None                          # the first brackets before the dash of the definition, whole
    for i, ch in enumerate(x):
        if ch == "(":
            if depth == 0 and inner is None: at = i
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and at is not None and inner is None: inner = x[at + 1:i]
        elif ch in "—–" and depth <= 0: break
    pl = [None, None]
    for part in (PLAIN.sub("\x02", inner).split(";") if inner else ()):      # the part of the brackets that holds the dates: before its dash the birth, after it the death
        m = re.search(r"[\x01\x02]", part)
        if not m: continue
        d_ = re.search(r"[—–]", part[m.end():]); sides = (part[:m.end() + d_.start()], part[m.end() + d_.end():]) if d_ else (part,)
        for k, side in enumerate(sides):
            m = AFTER.search(side)
            if m and m.group(1).strip(): pl[k] = m.group(1).strip()
        break
    depth = 0
    for ch in x:
        if ch == "(": depth += 1; num = False
        elif ch == ")": depth -= 1
        elif ch == ";": num = False                  # another part of the brackets ("in the documents - Jan Mazepa; 20 March 1639 - ...")
        elif ch.isdigit() or ch == "?": num = True
        elif ch in "—–":
            if depth <= 0: break                     # the dash of the definition: the brackets of the name are over
            dash = dash or num or one is not None    # the dash of a life stands after a date or a number, not after words
        elif ch == "\x01":
            if depth > 0 and not dash and one is None: one = dates[n]       # "(бл. 1096 - [[25 жовтня]] [[1154]])": a date after the dash is never the first
            elif depth > 0 and dash and two is None: two = dates[n]
            n += 1
    return one, two, pl[0], pl[1]
def take(title, text):
    a = ids.get(title)
    if a is None: return
    lead = first(text)
    if not lead: return
    if want & set(PLACES):
        for field, val in zip(PLACES, brackets(lead, want)):
            if val and field in want: rows.append((a, field, val)); seen[field] += 1
    lead = lead[:900]; got = set()
    for m in TPL.finditer(lead):
        name = m.group(1).strip().lower()
        if name in want and name not in got:
            got.add(name); val = " ".join(x.strip() for x in m.group(2).split("|") if x.strip() and "=" not in x)
            if val: rows.append((a, "{{" + name + "}}", val)); seen[name] += 1
t = None; ns = None; buf = None
with bz2.open(src, "rt", encoding="utf-8", errors="replace") as f:
    for line in f:
        if buf is not None:
            buf.append(line)
            if "</text>" in line:
                if ns == "0": n += 1; take(t, html.unescape("".join(buf)))
                buf = None
            continue
        s = line.strip()
        if s.startswith("<title>"): t = html.unescape(s[7:-8])
        elif s.startswith("<ns>"): ns = s[4:-5]
        elif s.startswith("<text"):
            body = line[line.find(">") + 1:]
            if "</text>" in body:
                if ns == "0": n += 1; take(t, html.unescape(body))
            else: buf = [body]
c.executescript("create table if not exists lead(art integer, field text, val text); delete from lead;"); c.executemany("insert into lead values (?,?,?)", rows)
c.execute("create index if not exists lead_art on lead(art)"); c.commit()
print(f"first sentences: {n} articles read, {len(rows)} typed values for {len({r[0] for r in rows})} things [{time.time()-t0:.0f} s]")
for k, v in seen.most_common(): print(f"  {k if k[0] == '(' else '{{' + k + '}}'}: {v}")
