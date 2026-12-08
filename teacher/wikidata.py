# wikidata.py - the teacher takes facts that lie in cells already. Wikidata says a fact as (a thing, a property, a
# value), with the rank of the statement and the time it holds for. Nothing is read from a text and nothing is guessed:
# one table (teacher/wikidata.tsv: our concept <tab> the property) says which property is which concept, and only a
# property that means one concept is in it. A person can check the table by eye; `check` prints what Wikidata itself
# calls every property.
#
# A thing is found by the title of its page in the Ukrainian Wikipedia (the site link of Wikidata), a value that is a
# thing in the same way. The answers are kept as they came (data/teacher/wikidata.sqlite): a run that stopped goes on
# from where it stopped, and the events can be made again without asking again.
#
# How a statement becomes a claim of the template (kb/typed.py), every time in the same way:
#   the statements   of a thing and a property, those of the best rank that is there (preferred, else normal); a
#                    deprecated one is never taken. This is the rule of Wikidata itself for "what holds".
#   a thing          the value has a page in the Ukrainian Wikipedia and the store has that page: the thing of the store.
#                    Else the Ukrainian label of the value, as a text. No Ukrainian label: no claim.
#   a date           the year, when the statement is exact to a year or finer and the year is of our era
#   a number         only in a unit the table names for the property (the third column: unit:factor to our unit);
#                    of several numbers each with its date, the latest
#   a text           as it is
# The witness is "wikidata", of its own origin, measured by its ways: a way is a property, and the graph measures every
# property apart against the cards (kb/graph.py, ways). One number for the whole of Wikidata would be wrong: a capital
# is said the same by both in 41 of 41, an occupation in 48 of 356 (a card names one, Wikidata several). The stage is "wikidata": all of it can be taken back by its stage (teacher/withdraw.py).
#
# usage: python3 -I teacher/wikidata.py check                         the properties of the table, as Wikidata names them
#        python3 -I teacher/wikidata.py fetch <store> [things=N]      ask for the statements of the things of the store
#        python3 -I teacher/wikidata.py events <store> <out.jsonl> [only=<a file of events: its things alone>]
import sys, os, json, time, sqlite3, collections, http.client, urllib.request, urllib.parse, urllib.error
from decimal import Decimal
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kb")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__)); AGENT = "kb-builder/0.1 (research; local build)"; SPARQL = "https://query.wikidata.org/sparql"; API = "https://www.wikidata.org/w/api.php"
SITE = "https://uk.wikipedia.org/"; OUT = os.environ.get("WIKIDATA") or os.path.join(HERE, "..", "data", "teacher", "wikidata.sqlite"); BATCH = 200      # WIKIDATA: another file for the answers (a trial on a part of the store)
def table(): return [tuple(l.rstrip("\n").split("\t")[:2]) for l in open(HERE + "/wikidata.tsv", encoding="utf-8") if l.strip()]
def units(): return {x[1]: {u.split(":")[0]: Decimal(u.split(":")[1]) for u in x[2].split()} for x in (l.rstrip("\n").split("\t") for l in open(HERE + "/wikidata.tsv", encoding="utf-8")) if len(x) > 2}
def ask(url, data, accept="application/json", tries=6):      # one question; a server that is busy is asked again later
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, urllib.parse.urlencode(data).encode(), {"User-Agent": AGENT, "Accept": accept}), timeout=90) as r: return r.read().decode("utf-8")
        except urllib.error.HTTPError as x:
            if x.code not in (429, 500, 502, 503, 504): raise
            time.sleep(float(x.headers.get("Retry-After") or 5 * 2 ** k))
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException): time.sleep(5 * 2 ** k)      # the line broke, also in the middle of an answer
    raise SystemExit(f"{url} does not answer")
def check():
    P = [p for _, p in table()]; L = {}
    for i in range(0, len(P), 45): L.update(json.loads(ask(API, {"action": "wbgetentities", "ids": "|".join(P[i:i + 45]), "props": "labels|datatype", "languages": "uk|en", "format": "json"}))["entities"])
    for c, p in table(): print(f"{c:24s} {p:6s} {L[p]['labels'].get('uk', {}).get('value')} | {L[p]['labels'].get('en', {}).get('value')} | {L[p]['datatype']}")
def query(titles):
    q = lambda t: '"' + t.replace("\\", "\\\\").replace('"', '\\"') + '"@uk'
    return ("SELECT ?t ?item ?p ?st ?v ?vt ?vl ?rank ?prec ?unit ?from ?to ?at WHERE { VALUES ?t { " + " ".join(map(q, titles)) + " } ?sl schema:name ?t ; schema:isPartOf <" + SITE + "> ; schema:about ?item . "
            "VALUES (?p ?pp ?ps ?psv) { " + " ".join(f"(wd:{p} p:{p} ps:{p} psv:{p})" for _, p in table()) + " } ?item ?pp ?st . ?st ?ps ?v ; wikibase:rank ?rank . "
            "OPTIONAL { ?st ?psv ?vn . OPTIONAL { ?vn wikibase:timePrecision ?prec } OPTIONAL { ?vn wikibase:quantityUnit ?unit } } "
            "OPTIONAL { ?vs schema:about ?v ; schema:isPartOf <" + SITE + "> ; schema:name ?vt } OPTIONAL { ?v rdfs:label ?vl FILTER(lang(?vl) = \"uk\") } "
            "OPTIONAL { ?st pq:P580 ?from } OPTIONAL { ?st pq:P582 ?to } OPTIONAL { ?st pq:P585 ?at } }")
COLS = ("t", "item", "p", "st", "v", "vt", "vl", "rank", "prec", "unit", "from", "to", "at")
def answer(titles, lost):                            # the statements of these pages. An answer cut off in the middle (the service stops a question after a minute) is asked again in halves; one page that is still cut off is written down as lost
    try: return json.loads(ask(SPARQL, {"query": query(titles)}, "application/sparql-results+json"))["results"]["bindings"]
    except json.JSONDecodeError:
        if len(titles) == 1: lost.append(titles[0]); return []
        h = len(titles) // 2; time.sleep(1); return answer(titles[:h], lost) + answer(titles[h:], lost)
def things_of(only): return {json.loads(l)["record"]["thing"] for l in open(only, encoding="utf-8") if '"type": "thing"' in l}      # the things a file of events names
def fetch(store, things=None, lo=0, hi=None, only=None):        # lo, hi: only the things numbered from lo up to hi - several runs may ask for parts of the store at once
    w = sqlite3.connect("file:" + os.path.join(store, open(store + "/world").read().strip()) + "?mode=ro", uri=True); o = sqlite3.connect(OUT, timeout=600, isolation_level=None); hi = hi if hi is not None else 10 ** 12
    o.executescript("create table if not exists st(art integer, item text, p text, st text, v text, vt text, vl text, rank text, prec integer, unit text, t0 text, t1 text, at text); create index if not exists st_art on st(art); create table if not exists done(art integer primary key, n integer);")
    last = o.execute("select max(art) from done where art >= ? and art < ?", (lo, hi)).fetchone()[0]; last = lo - 1 if last is None else last; t0 = time.time(); asked = got = 0; short = lambda u: u and u.rsplit("/", 1)[-1].rsplit("#", 1)[-1]
    while things is None or asked < things:
        if only and not isinstance(only, list): keep = things_of(only); only = [(a, t) for a, s_, t in w.execute("select id, sid, title from art order by id") if s_ in keep]
        rows = [r for r in only if r[0] > last][:BATCH] if only else w.execute("select id, title from art where id > ? and id < ? order by id limit ?", (last, hi, BATCH)).fetchall()
        if not rows: break
        by = {}; [by.setdefault(t, a) for a, t in rows]
        lost = []; R = answer(list(by), lost)
        out = [(by[b["t"]["value"]],) + tuple(None if c not in b else short(b[c]["value"]) if c in ("item", "p", "st", "rank", "unit") or (c == "v" and b[c]["type"] == "uri") else b[c]["value"] for c in COLS[1:]) for b in R]
        o.execute("begin immediate"); o.executemany("insert into st values (?,?,?,?,?,?,?,?,?,?,?,?,?)", out); o.executemany("insert or replace into done values (?, ?)", [(a, -1 if t in lost else 0) for a, t in rows]); o.execute("commit")
        last = rows[-1][0]; asked += len(rows); got += len(out)
        if asked % (BATCH * 25) == 0 or things: print(f"  {asked} things asked, {got} statements, the last thing {last}  [{time.time() - t0:.0f} s]", flush=True)
        time.sleep(1)                                # one question at a time, with a pause: the service is shared
    print(f"{OUT}: things {lo} .. {last} asked; lost (the answer is too long for the service): {o.execute('select count(*) from done where n = -1').fetchone()[0]}; statements kept {o.execute('select count(*) from st').fetchone()[0]}, things with a statement {o.execute('select count(distinct art) from st').fetchone()[0]} of {o.execute('select count(*) from done').fetchone()[0]}  [{time.time() - t0:.0f} s]")
def events(store, out, only=None):
    import typed, wiki
    w = sqlite3.connect("file:" + os.path.join(store, open(store + "/world").read().strip()) + "?mode=ro", uri=True); o = sqlite3.connect(f"file:{OUT}?mode=ro", uri=True)
    kind = dict(sqlite3.connect(f"file:{store}/kb.sqlite?mode=ro", uri=True).execute("select name, shape from concept")); concept = {p: c for c, p in table() if c in kind}; U = units(); n = collections.Counter()
    sid = {}; bytitle = {}
    for a, s_, t in w.execute("select id, sid, title from art"): sid[a] = s_; bytitle[t] = s_
    keep = things_of(only) if only else None
    BY = "teacher/wikidata.py"; fo = open(out + ".part", "w", encoding="utf-8")
    fo.write(typed.event("wikidata/witness", "wikidata", {"type": "witness", "witness": "wikidata", "of": "wikidata", "measure": "ways", "how": "the statements of Wikidata, of the best rank, laid in the template by the table teacher/wikidata.tsv; a way is a property, measured apart against the cards"}, by=BY, ver="1"))
    def claims(a, p, S):                             # the statements of one thing and one property -> [(the name of the statement, the value, the key)]
        best = "PreferredRank" if any(x[4] == "PreferredRank" for x in S) else "NormalRank"; S = sorted({x[0]: x for x in S if x[4] == best}.values()); k = kind[concept[p]]; out = []
        if k == "num" and len(S) > 1 and all(x[7] for x in S): S = [max(S, key=lambda x: (x[7], x[0]))]
        for st, v, vt, vl, rank, prec, unit, at in S:
            if k == "year":
                if prec is None or prec < 9 or v.startswith("-") or len(v.split("-")[0]) != 4: n["not said: a date not exact to a year, or before our era"] += 1; continue
                y = str(int(v[:4])); out.append((st, {"text": y}, y))
            elif k == "num":
                f = U.get(p, {}).get(unit)
                if f is None: n["not said: a number in a unit the table does not name"] += 1; continue
                x = format((Decimal(v) * f).normalize(), "f"); out.append((st, {"number": x}, x))
            elif vt is not None or (len(v) > 1 and v[0] == "Q" and v[1:].isdigit()):
                if vt in bytitle and bytitle[vt] != sid[a] and (keep is None or bytitle[vt] in keep): out.append((st, {"thing": bytitle[vt]}, wiki.label(vt))); n["a value that is a thing of the store"] += 1
                elif vt or vl: out.append((st, {"text": wiki.label(vt or vl)}, wiki.label(vt or vl))); n["a value that is a name only"] += 1
                else: n["not said: a value with no Ukrainian name"] += 1
            else: out.append((st, {"text": v}, v))
        return out
    cur = None; G = collections.defaultdict(list)
    def flush():
        for p, S in sorted(G.items()):
            for st, value, key in claims(cur, p, S):
                if not key.strip() or len(key) > 300: n["not said: an empty or too long value"] += 1; continue
                e = typed.event(f"{sid[cur]}/wikidata/{st}", "wikidata", {"type": "claim", "thing": sid[cur], "concept": concept[p], "value": value, "key": key, "witness": "wikidata", "way": p, "stage": "wikidata"}, by=BY, ver="1", doc=st)
                bad = typed.check(json.loads(e))
                if bad: n[f"not said: the template refuses ({bad[:60]})"] += 1; continue
                fo.write(e); n["claims"] += 1; n[f"  {concept[p]}"] += 1
        G.clear()
    for a, p, st, v, vt, vl, rank, prec, unit, at in o.execute("select art, p, st, v, vt, vl, rank, prec, unit, at from st where rank != 'DeprecatedRank' order by art, p, st"):
        if a != cur: flush(); cur = a
        if p in concept and a in sid and (keep is None or sid[a] in keep): G[p].append((st, v, vt, vl, rank, prec, unit, at))
    flush(); fo.close(); os.replace(out + ".part", out)
    for k, c in sorted(n.items(), key=lambda x: (x[0].startswith("  "), -x[1])): print(f"{c:9d}  {k}")
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["check"]: check()
    elif a[:1] == ["fetch"]: fetch(a[1], *(next((int(x[len(k) + 1:]) for x in a if x.startswith(k + "=")), d) for k, d in (("things", None), ("lo", 0), ("hi", None))), only=next((x[5:] for x in a if x.startswith("only=")), None))
    elif a[:1] == ["events"]: events(a[1], a[2], next((x[5:] for x in a if x.startswith("only=")), None))
    else: sys.exit(__doc__ or "usage: wikidata.py check | fetch <store> [things=N] | events <store> <out.jsonl> [only=FILE]")
