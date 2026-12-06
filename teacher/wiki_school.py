# wiki_school.py - a tool of the teacher: the school that makes the cards clean and finds the rules to read the text by.
# The teacher wrote a textbook (teacher/textbook.tsv): the clean concepts and the raw fields of the cards that mean each.
#   1. clean cards   - the raw cards (teacher/wiki_boxes.py) are brought to the concepts of the textbook, the values are
#                      cleaned: know(art, concept, val, key)
#   2. the words     - the words that the text uses near a concept, found as the model finds them (kb/school.py)
#   3. the rules     - "the first year after the word народився is the date of birth". A rule is tried twice: on the articles
#                      that have the concept (does it take the value of the card? 8 of 10 and more) and on the articles
#                      that do not have it (does it keep silent there? in 95 of 100 and more)
#   3b. the owner    - what an article is about (a person, a work, a place) by the words of its first sentence
# Output, on the desk of the teacher (teacher/wiki.py, desk): tables know, rule, owner, kindword, kindprior.
# teacher/wiki_claims.py writes the clean cards as claims; teacher/wiki_fill.py reads the text by the rules.
# usage: python3 -I teacher/wiki_school.py data/kb data/tok.json teacher/textbook.tsv [articles per concept, default 3000]
import sys, os, re, math, random, time
from fractions import Fraction
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wiki
from common import stems, stem, WORD
from school import kstems, find, shape, SHAPES, YEARRE
# What the teacher knows of the writing of the source. A place is written with its kind before the name ("с. Вороніж",
# "місто Кременець"): the kind is not a part of the name. A number is written with spaces, with commas or points between
# the thousands ("85,372,377"), or with a word of size ("1,41 млрд", "337,2 тис."): the whole of it is the number.
KINDS = re.compile(r"(?:(?:[смхрc]|сел)\.|(?:село|місто|містечко|смт|селище міського типу|селище|с-ще|хутір|присілок|станиця|слобода|річка)(?![^\W\d_]))\s*")
SIZES = {"тис": "тис", "тисяч": "тис", "тисячі": "тис", "млн": "млн", "мільйон": "млн", "мільйона": "млн", "мільйони": "млн", "мільйонів": "млн", "млрд": "млрд", "мільярд": "млрд", "мільярда": "млрд", "мільярди": "млрд", "мільярдів": "млрд"}
NUM = re.compile(r"(\d{1,3}(?:[,.]\d{3}){2,}(?!\d)|\d[\d  ]*(?:[.,]\d+)?)(?:\s*([^\W\d_]+))?")
def number(v):                                       # the number a value of a card begins to say, as it is written: "85 372 377", "1,41 млрд", "2061"
    m = NUM.search(v)
    if not m: return None
    x = m.group(1).strip(); size = SIZES.get((m.group(2) or "").lower())
    if re.fullmatch(r"\d{1,3}(?:[,.]\d{3}){2,}", x): x = re.sub(r"[,.]", " ", x)
    return x + (" " + size if size else "")
JUNK = re.compile(r"\d+px|\.svg|\.jpe?g|\.png|\.gif|https?:|www\.|\{\{|\}\}|\[\[|<", re.I)
def clean(v, sh):                                    # the value of a raw card as the textbook wants it, or None
    v = (v or "").strip()
    if sh in ("year", "num"):
        if not v or len(v) > 80 or JUNK.search(v): return None
        if sh == "year": m = YEARRE.search(v); return m.group(0) if m else None
        return number(v)
    # a name or a word: what stands before the first comma, bracket or note, without the quotation marks around it
    # ("«Олд-Траффорд»", "Єрусалим (не визнана ...)", "Сукре <!-- ... "); the rest of the value is not judged
    k = re.split(r"[,(;/<]", KINDS.sub("", v, 1) if KINDS.match(v) else v)[0].strip().strip("«»\"„“”").strip(); w = WORD.findall(k)
    if not k or len(k) > 80 or JUNK.search(k): return None
    if not w or len(w) > 6 or w[0][0].isdigit() or (sh == "name" and not k[0].isupper()): return None
    return k
def grab(words, st, i, side, sh):                   # the nearest thing of the shape sh on one side of the word at i: (text, stems)
    rng = range(i + 1, min(len(st), i + 9)) if side > 0 else range(i - 1, max(-1, i - 9), -1)
    for j in rng:
        w = words[j]
        if sh == "year":
            if re.fullmatch(r"1\d{3}|20\d{2}", w): return w, [w]
        elif sh == "num":
            if re.match(r"\d", w): return w, [re.sub(r"\D", "", w)]
        elif sh == "name":
            if w[0].isupper() and len(w) > 2 and j > 0:
                a = b = j
                while b + 1 < len(words) and b - a < 2 and words[b + 1][0].isupper(): b += 1
                while a - 1 > 0 and b - a < 2 and words[a - 1][0].isupper(): a -= 1
                return " ".join(words[a:b + 1]), st[a:b + 1]
        elif w[0].islower() and len(w) > 3: return w, [st[j]]
    return None
def same(e, k, sh): return e == k if sh in ("year", "num") else bool(e) and bool(k) and (set(e) <= set(k) or set(k) <= set(e))
OWNERS = ("людина", "твір", "держава", "місце", "водойма", "небесне тіло", "речовина", "виріб", "організація")
OTHER = "інше"                                       # an article of no owner of the textbook (an animal, an event, an idea): nothing is read from its text
def textbook(path):                                  # the textbook is typed: a line that breaks the template stops the school
    out = []; names = set(); owner = {}
    for n, l in enumerate(open(path, encoding="utf-8"), 1):
        if not l.strip() or l.startswith("#"): continue
        p = l.rstrip("\n").split("\t"); bad = lambda why: sys.exit(f"{path}, line {n}: {why}\n  {l.rstrip()}")
        if len(p) != 4: bad(f"4 columns are needed (concept, type, owner, fields), {len(p)} found")
        c_, sh, ow, fs = p[0].strip(), p[1].strip(), [o.strip() for o in p[2].split("|")], [f.strip() for f in p[3].split("|")]
        if not c_ or c_ in names: bad("the concept has no name" if not c_ else f"the concept «{c_}» is given twice")
        if sh not in SHAPES: bad(f"the type «{sh}» is not one of: {', '.join(SHAPES)}")
        for o in ow:
            if o not in OWNERS: bad(f"the owner «{o}» is not one of: {', '.join(OWNERS)}")
        if not all(fs) or "~" in fs: bad("an empty name of a raw field")
        for f in [f.lstrip("~") for f in fs]:
            if f in owner: bad(f"the raw field «{f}» already belongs to the concept «{owner[f]}»")
            owner[f] = c_
        names.add(c_); out.append((c_, sh, ow, fs))
    return out
def ownerof(concepts, OW):                           # the owner that the concepts of a card point to, when they agree
    # The shares are added as exact fractions: a sum of 1/2 and 1/3 in floating point depends on the order of the concepts,
    # and two owners that tie exactly must tie in every run (then the card names no owner).
    sc = {}
    for c_ in concepts:
        for o in OW[c_]: sc[o] = sc.get(o, 0) + Fraction(1, len(OW[c_]))
    top = sorted(sc.items(), key=lambda x: (-x[1], x[0]))
    return top[0][0] if top and top[0][1] >= 1 and (len(top) == 1 or top[0][1] > top[1][1]) else None
def guess(st, kw, prior):                            # the owner by the words of the first sentence: (owner, how sure)
    sc = dict(prior)
    for x in set(st):
        r = kw.get(x)
        if r:
            for o, lp in r.items(): sc[o] += lp
    m = max(sc.values()); z = sum(math.exp(v - m) for v in sc.values()); o = max(sc, key=sc.get)
    return o, 1.0 / z
def test():
    assert clean("с. Вороніж,, Чернігівська губернія", "name") == "Вороніж" and clean("м.Долина, тепер", "name") == "Долина" and clean("хутір Мотронівка", "name") == "Мотронівка"
    assert clean("село Веселий Поділ Хорольського повіту", "name") == "Веселий Поділ Хорольського повіту" and clean("Селище (Крим)", "name") == "Селище" and clean("місто", "name") is None
    assert clean("Москва, РРФСР", "name") == "Москва" and clean("біля Вінниці", "name") is None and clean("гривня", "word") == "гривня"
    assert clean("85,372,377", "num") == "85 372 377" and clean("1.234.567 осіб", "num") == "1 234 567" and clean("1,41 млрд", "num") == "1,41 млрд" and clean("337,2 тис. осіб (2024)", "num") == "337,2 тис"
    assert clean("287 135", "num") == "287 135" and clean("2061 м", "num") == "2061" and clean("85,372", "num") == "85,372" and clean("143.67", "num") == "143.67" and clean("9 березня 1814", "year") == "1814"
    print("wiki_school: the tool holds")
if __name__ == "__main__":
    if len(sys.argv) == 1: test(); sys.exit()
    import wiki, school
    from kb import KB
    d, tokp, tbp = sys.argv[1:4]; CAP = int(sys.argv[4]) if len(sys.argv) > 4 else 3000; t0 = time.time()
    kb = KB(d, tokp); c = wiki.desk(d); rnd = random.Random(1); TB = textbook(tbp); SH = {c_: sh for c_, sh, ow, fs in TB}; OW = {c_: ow for c_, sh, ow, fs in TB}; f2c = {f: c_ for c_, sh, ow, fs in TB for f in fs}
    loose = {f[1:]: c_ for f, c_ in f2c.items() if f.startswith("~")}
    # 1. the clean cards
    know = {}; raw = 0
    for a, f, v in c.execute("select art, field, val from box"):
        c_ = f2c.get(f)
        if not c_: continue
        raw += 1; k = clean(v, SH[c_])
        if k and (a, c_) not in know: know[(a, c_)] = (v.strip(), k)
    # A loose field ("~рік": the year of a film, but also of a census or of a season) is taken only from a card whose
    # other fields name an owner of its concept.
    mine = {}; nl = 0
    for a, c_ in know: mine.setdefault(a, []).append(c_)
    for a, f, v in c.execute("select art, field, val from box") if loose else ():
        c_ = loose.get(f)
        if not c_ or (a, c_) in know or ownerof(mine.get(a, ()), OW) not in OW[c_]: continue
        raw += 1; k = clean(v, SH[c_])
        if k: know[(a, c_)] = (v.strip(), k); nl += 1
    c.executescript("drop table if exists know; create table know(art integer, concept text, val text, key text);")
    c.executemany("insert into know values (?,?,?,?)", [(a, c_, v, k) for (a, c_), (v, k) in know.items()]); c.execute("create index know_art on know(art)"); c.commit()
    has = {}; byc = {}
    for (a, c_), (v, k) in know.items(): has.setdefault(a, {})[c_] = kstems(k, SH[c_]); byc.setdefault(c_, []).append(a)
    NALL = c.execute("select count(*) from art").fetchone()[0]
    print(f"textbook: {len(TB)} concepts from {len(f2c)} raw fields (the raw cards have {c.execute('select count(distinct field) from box').fetchone()[0]})")
    print(f"clean cards: {len(know)} of {raw} raw values ({nl} by a loose field), for {len(has)} articles of {NALL} [{time.time()-t0:.0f} s]", flush=True)
    # 2. the words of a concept: found as the model finds them (kb/school.py), on the same sample
    sample = school.chosen(byc, CAP, rnd); idx, tstems, _ = kb.titleindex(); read = lambda a: school.read(kb, a)
    cw, lex, said, tried, first = school.words(kb, sample, has, SH, tstems)
    print(f"words: read {len(sample)} articles, {len(cw)} words of concepts [{time.time()-t0:.0f} s]", flush=True)
    # 3. the rules, tried where the concept is and where it is not
    trig = {}
    for c_, ts in lex.items():
        for t in ts: trig.setdefault(t, []).append(c_)
    fired = {}; right = {}; neg = {}; posn = dict.fromkeys(SH, 0); negn = dict.fromkeys(SH, 0)
    for n, a in enumerate(sample):
        mine = has[a]; done = set()
        for c_ in SH:
            if c_ in mine: posn[c_] += 1
            else: negn[c_] += 1
        for words, st in read(a):
            pos = {}
            for i, t in enumerate(st): pos.setdefault(t, i)
            for t, i in pos.items():
                for c_ in trig.get(t, ()):
                    for side in (1, -1):
                        r = (c_, t, side)
                        if r in done: continue                          # the first place where a rule works is its answer
                        e = grab(words, st, i, side, SH[c_])
                        if not e: continue
                        done.add(r)
                        if c_ in mine: fired[r] = fired.get(r, 0) + 1; right[r] = right.get(r, 0) + same(e[1], mine[c_], SH[c_])
                        else: neg[r] = neg.get(r, 0) + 1
    rules = []
    for r in fired:
        c_, t, side = r; nc = len(byc[c_])
        if right[r] < 30: continue
        if right[r] >= 0.8 * fired[r]: rules.append((c_, t, side, SH[c_], right[r] / fired[r], fired[r]))
    print(f"rules: tried {len(fired)}, kept {len(rules)} (right in 80% or more where the concept is), for {len({r[0] for r in rules})} concepts [{time.time()-t0:.0f} s]", flush=True)
    # 3b. the owner of an article by the words of its first sentence ("письменник" - a person, "село" - a place).
    # The cards give the answer for the articles that have them; nine of ten teach, one of ten checks.
    lab = {a: ownerof(has[a], OW) for a in sample}
    rest_ = [a for (a,) in c.execute("select distinct art from box") if a not in has]; rest_ = rnd.sample(rest_, min(len(rest_), 30000))    # cards with no concept of the textbook
    for a in rest_:
        lab[a] = OTHER; x = next(read(a), None); first[a] = set(x[1][:40]) - set(tstems[a]) if x else set()
    arts = [a for a in list(sample) + rest_ if lab[a] and first.get(a)]; rnd.shuffle(arts); cut = len(arts) // 10
    test, train = arts[:cut], arts[cut:]; cnt = {}; no = dict.fromkeys(OWNERS + (OTHER,), 0)
    for a in train:
        no[lab[a]] += 1
        for x in first[a]: cnt.setdefault(x, {}); cnt[x][lab[a]] = cnt[x].get(lab[a], 0) + 1
    live = [o for o in OWNERS + (OTHER,) if no[o] >= 50]; prior = {o: math.log(no[o] / len(train)) for o in live}
    kw = {x: {o: math.log((d_.get(o, 0) + 0.5) / (no[o] + 1.0)) - math.log((sum(d_.values()) + 0.5) / (len(train) + 1.0)) for o in live} for x, d_ in cnt.items() if sum(d_.values()) >= 5}
    ok = n6 = ok6 = 0
    for a in test:
        o, pr = guess(first[a], kw, prior); ok += o == lab[a]
        if pr >= 0.8: n6 += 1; ok6 += o == lab[a]
    print(f"owner of an article by its first sentence: taught on {len(train)}, checked on {len(test)}: right {ok/max(1,len(test)):.0%}; when sure (80% and more) it answers for {n6/max(1,len(test)):.0%} and is right in {ok6/max(1,n6):.0%}", flush=True)
    c.executescript("drop table if exists rule; drop table if exists fact; drop table if exists kindword; drop table if exists kindprior; drop table if exists owner;"
                    "create table kindword(stem text, owner text, lp real); create table kindprior(owner text primary key, lp real); create table owner(concept text, owner text);"
                    "create table rule(concept text, stem text, side integer, shape text, prec real, n integer);")
    c.executemany("insert into kindword values (?,?,?)", [(x, o, lp) for x, r in kw.items() for o, lp in r.items()]); c.executemany("insert into kindprior values (?,?)", list(prior.items()))
    c.executemany("insert into owner values (?,?)", [(c_, o) for c_, ow in OW.items() for o in ow]); c.execute("create index kindword_s on kindword(stem)")
    c.executemany("insert into rule values (?,?,?,?,?,?)", rules); c.commit()
    print("concept: clean cards; told in the text; its words; its rules")
    for c_, sh, ow, fs in TB:
        rs = sorted((r for r in rules if r[0] == c_), key=lambda r: -r[5])[:3]
        print(f"  {c_} ({sh}): {len(byc.get(c_, ()))}; {said[c_]}/{tried[c_]}; {', '.join(lex[c_][:8])}; " + "; ".join(f"{'after' if r[2] > 0 else 'before'} «{r[1]}» {r[4]:.0%}" for r in rs))
    print(f"done in {time.time()-t0:.0f} s")
