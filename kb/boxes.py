# boxes.py - cards from the source itself: the raw Wikipedia dump keeps an "infobox" at the top of an article,
# a list of "field = value" (date of birth, capital, currency, height ...). The cleaned text lost them.
# One pass over the dump: for every article of the store, its fields go to the table box(art, field, val).
# usage: python3 -I kb/boxes.py data/wiki/ukwiki-raw.xml.bz2 data/kb
import sys, os, re, bz2, sqlite3, time, html
src, d = sys.argv[1:3]; LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else 0; c = sqlite3.connect(d + "/kb.sqlite"); t0 = time.time()
c.executescript("drop table if exists box; create table box(art integer, field text, val text);")
ids = {t: a for a, t in c.execute("select id, title from art")}
def block(text, i):                                  # the template that opens at text[i:i+2] == "{{", with its nested ones
    depth = 0; j = i
    while j < len(text) - 1:
        two = text[j:j + 2]
        if two == "{{": depth += 1; j += 2
        elif two == "}}":
            depth -= 1; j += 2
            if depth == 0: return text[i + 2:j - 2]
        else: j += 1
    return None
def parts(b):                                        # split by "|" outside of nested {{ }} and [[ ]]
    out = []; cur = []; dc = ds = 0; j = 0
    while j < len(b):
        two = b[j:j + 2]
        if two == "{{": dc += 1; cur.append(two); j += 2
        elif two == "}}": dc -= 1; cur.append(two); j += 2
        elif two == "[[": ds += 1; cur.append(two); j += 2
        elif two == "]]": ds -= 1; cur.append(two); j += 2
        elif b[j] == "|" and dc == 0 and ds == 0: out.append("".join(cur)); cur = []; j += 1
        else: cur.append(b[j]); j += 1
    out.append("".join(cur)); return out
def clean(v):
    v = html.unescape(v); v = re.sub(r"<ref[^>]*?/>|<ref.*?</ref>|<!--.*?-->", "", v, flags=re.S); v = re.sub(r"<br\s*/?>", ", ", v); v = re.sub(r"<[^>]+>", "", v)
    for _ in range(4): v = re.sub(r"\{\{([^{}]*)\}\}", lambda m: " ".join(x for x in m.group(1).split("|")[1:] if "=" not in x), v)   # {{ДН|9|3|1814}} -> 9 3 1814
    v = re.sub(r"\[\[(?:Файл|File|Зображення|Image):[^\]]*\]\]", "", v); v = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", v); v = re.sub(r"\[\[([^\]]*)\]\]", r"\1", v)
    v = re.sub(r"\[https?://\S+\s*([^\]]*)\]", r"\1", v); v = v.replace("'''", "").replace("''", "").replace("\xa0", " ").replace("&nbsp;", " ")
    return re.sub(r"\s+", " ", v).strip(" ,;")
rows = []; nart = nbox = 0; title = None; ns = None; buf = None
def take(title, text):
    global nbox
    a = ids.get(title)
    if a is None: return
    i = text.find("{{"); tried = 0
    while i != -1 and i < 4000 and tried < 6:
        b = block(text, i); tried += 1
        if b is None: return
        ps = parts(b); kv = [p.split("=", 1) for p in ps[1:] if "=" in p]
        kv = [(k.strip().lower().replace("_", " "), clean(v)) for k, v in kv]; kv = [(k, v) for k, v in kv if v and len(k) < 40 and len(v) < 300]
        if len(kv) >= 4:
            rows.extend((a, k, v) for k, v in kv); nbox += 1; return
        i = text.find("{{", i + len(b) + 4)
with bz2.open(src, "rt", encoding="utf-8", errors="replace") as f:
    for line in f:
        if buf is not None:
            if len(buf) < 12000: buf += line
            if "</text>" in line:
                if ns == "0": nart += 1; take(title, html.unescape(buf))
                buf = None
            continue
        s = line.strip()
        if s.startswith("<title>"): title = html.unescape(s[7:-8])
        elif s.startswith("<ns>"): ns = s[4:-5]
        elif s.startswith("<text"):
            body = line[line.find(">") + 1:]
            if "</text>" in body:
                if ns == "0": nart += 1; take(title, html.unescape(body))
            else: buf = body
        if LIMIT and nart >= LIMIT: break
        if len(rows) > 500000: c.executemany("insert into box values (?,?,?)", rows); rows = []; print(f"  {nart} articles, {nbox} cards  [{time.time()-t0:.0f}s]", flush=True)
c.executemany("insert into box values (?,?,?)", rows); c.execute("create index box_art on box(art)"); c.commit()
print(f"boxes: {nart} articles in the dump, {nbox} cards, {c.execute('select count(*) from box').fetchone()[0]} fields, {time.time()-t0:.0f} s")
for k, n in c.execute("select field, count(*) n from box group by field order by n desc limit 40"): print(f"  {n:7d} {k}")
