# wiki_boxes.py - a tool of the teacher. Cards from the source itself: the raw Wikipedia dump keeps an "infobox" at the top of an article,
# a list of "field = value" (date of birth, capital, currency, height ...). The cleaned text lost them.
# Two passes over the dump: for every article of the store, its fields go to the table box(art, field, val).
#
# Which template is the card: the first one that opens at the start of a line before the first heading of the article
# and has four named fields or more that are filled. A citation stands inside a sentence and a navigation table stands
# at the foot, so neither is taken; the place in the text is not measured in letters.
# An article that was renamed after the store was made stands in the dump as a redirect to its new title: the first
# pass reads the redirects of the titles of the store, the second gives the card of the new page to the old article.
# The table stands on the desk of the teacher (teacher/wiki.py, desk); the store of the model is only read (its things).
# usage: python3 -I teacher/wiki_boxes.py data/wiki/ukwiki-raw.xml.bz2 data/kb
import sys, os, re, bz2, sqlite3, time, html
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wiki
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
REDIR = re.compile(r"\s*#\s*(?:перенаправлення|перенаправление|redirect)\s*:?\s*\[\[([^\]|#]+)", re.I)
def pages(src):                                      # the dump -> (title, text) of every article page
    title = None; ns = None; buf = None
    with bz2.open(src, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if buf is not None:
                buf.append(line)
                if "</text>" in line:
                    if ns == "0": yield title, html.unescape("".join(buf))
                    buf = None
                continue
            s = line.strip()
            if s.startswith("<title>"): title = html.unescape(s[7:-8])
            elif s.startswith("<ns>"): ns = s[4:-5]
            elif s.startswith("<text"):
                body = line[line.find(">") + 1:]
                if "</text>" in body:
                    if ns == "0": yield title, html.unescape(body)
                else: buf = [body]
def card(text):                                      # the fields of the card of an article, or None
    m = re.search(r"^==", text, re.M); lead = text[:m.start()] if m else text
    for m in re.finditer(r"^[ \t]*\{\{", lead, re.M):
        b = block(text, m.end() - 2)
        if b is None: return None
        kv = [p.split("=", 1) for p in parts(b)[1:] if "=" in p]
        kv = [(k.strip().lower().replace("_", " "), clean(v)) for k, v in kv]; kv = [(k, v) for k, v in kv if v and len(k) < 40 and len(v) < 300]
        if len(kv) >= 4: return kv
    return None
if __name__ == "__main__":
    src, d = sys.argv[1:3]; c = wiki.desk(d); t0 = time.time(); ids = {t: a for a, t in c.execute("select id, title from art")}
    moved = {}; nart = 0                             # the new title -> the articles of the store that were renamed to it
    for title, text in pages(src):
        nart += 1; m = REDIR.match(text[:300]) if title in ids else None
        if m: t = m.group(1).strip().replace("_", " "); t = t[:1].upper() + t[1:]; moved.setdefault(t, []).append(ids[title])
    print(f"  {nart} articles in the dump; {sum(len(v) for v in moved.values())} articles of the store are redirects there  [{time.time()-t0:.0f}s]", flush=True)
    rows = []; own = set(); late = {}; nbox = 0
    for title, text in pages(src):
        a = ids.get(title); to = moved.get(title)
        if a is None and not to: continue
        if REDIR.match(text[:300]): continue
        kv = card(text)
        if not kv: continue
        if a is not None: rows.extend((a, k, v) for k, v in kv); own.add(a); nbox += 1
        for a2 in to or (): late[a2] = kv            # the card of the page an article was renamed to
    for a2, kv in late.items():
        if a2 not in own: rows.extend((a2, k, v) for k, v in kv); nbox += 1
    c.executescript("drop table if exists box; create table box(art integer, field text, val text);")
    c.executemany("insert into box values (?,?,?)", rows); c.execute("create index box_art on box(art)"); c.commit()
    print(f"boxes: {nart} articles in the dump, {nbox} cards ({len([a for a in late if a not in own])} of them by a redirect), {len(rows)} fields, {time.time()-t0:.0f} s")
    for k, n in c.execute("select field, count(*) n from box group by field order by n desc limit 40"): print(f"  {n:7d} {k}")
