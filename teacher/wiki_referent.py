# wiki_referent.py - a tool of the teacher: what a thing is and how it is pointed at -> the events "referent" (kb/typed.py).
#
# A follow-up question says "вона", "він", "там". Which thing a form may mean, the model decides by comparing marks; the
# marks are said here. This file knows Ukrainian.
#
#   what the thing is    the owner of the article, as the school of the teacher tells it (teacher/wiki_school.py): by the
#                        concepts of its card, or by the words of its first sentence when that is sure (0.8 and more)
#                          людина -> person      твір -> work      держава, місце, водойма -> place      організація -> body
#   gender and number    read from the grammar of the article, each sign on its own:
#     the definition     the first word after the dash of the first sentence agrees with what the thing is called:
#                        "— український поет" (m), "— збірка" (f), "— місто" (n), "— гори" (pl)
#     the title          the first word of the title: "Франція" (f), "Чорне море" (n), "Карпати" (pl). Not for a person.
#     the bracket        the word in the brackets of the title: "Кобзар (збірка)" (f), "Тіні забутих предків (фільм)" (m)
#     the patronymic     of a person: "Григорович" (m), "Петрівна" (f)
#   A person has one gender: signs that disagree leave it unknown. Another thing is pointed at by its name and by what it
#   is called ("Кобзар" - "він"; the book - "вона"), so all its signs stay, as readings.
#   The gender of a word is read from its ending. It is a rule of thumb, not a dictionary: a word that ends in a soft
#   sign says nothing, and "Дніпро" is read as neuter. What is not known is not said.
#
# usage: python3 -I teacher/wiki_referent.py data/kb data/tok.json OUT.jsonl
#        python3 -I teacher/wiki_referent.py                                    checks the tool
import sys, os, re, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kb")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KIND = {"людина": "person", "твір": "work", "держава": "place", "місце": "place", "водойма": "place", "організація": "body"}
W = re.compile(r"[^\W\d_]+(?:['’ʼ-][^\W\d_]+)*"); ROUND = re.compile(r"\([^()]*\)"); DASH = re.compile(r"\s[—–-]\s"); NEUT = re.compile(r"(нн|тт|лл|чч|жж|шш|дд|сс|зз|[б-щ]['’ʼ])я$")
SKIP = {"це", "один", "одна", "одне", "одні", "є", "був", "була", "було", "були", "найбільш", "також", "так", "й", "і", "та", "у", "в", "на", "з", "із"}
def plain(t): return t.replace("́", "")
def ending(w):                                       # a word in the nominative -> (gender, number) by its ending, or None
    w = plain(w).lower()
    if len(w) < 3 or w.endswith("ь"): return None
    if NEUT.search(w) or w[-1] in "еєо": return "n", "sg"
    if w.endswith(("ий", "ій", "їй")): return "m", "sg"
    if w[-1] in "ая": return "f", "sg"
    if w[-1] in "іиї": return None, "pl"
    return ("m", "sg") if w[-1] not in "аеєиіїоуюя" else None
def first(text):                                     # the first word of a text that may carry its gender
    for w in W.findall(text):
        if w.lower() not in SKIP: return w
def signs(title, sentence, person):                  # -> {sign: (gender, number)}
    out = {}; t = title; s = plain(sentence or "")
    while ROUND.search(s): s = ROUND.sub(" ", s)
    m = DASH.search(s)
    if m:
        w = first(s[m.end():])
        if w and ending(w): out["definition"] = ending(w)
    b = re.search(r"\(([^()]*)\)\s*$", t); head = ROUND.sub(" ", t).strip(" «»\"")
    if b:
        w = first(b.group(1))
        if w and w[0].islower() and ending(w): out["bracket"] = ending(w)
    if person:
        for w in W.findall(head):
            if re.search(r"(ович|евич|йович|ич)$", w) and w != W.findall(head)[0]: out["patronymic"] = ("m", "sg")
            elif re.search(r"(івна|ївна)$", w): out["patronymic"] = ("f", "sg")
    else:
        w = first(head)
        if w and ending(w): out["title"] = ending(w)
    return out
def agree(sg, person):                               # the signs -> {"gender": [...], "number": [...]}, only what is known
    g = [x[0] for x in sg.values() if x[0]]; n = [x[1] for x in sg.values()]
    if person: return {"gender": [g[0]], "number": ["sg"]} if g and len(set(g)) == 1 else {}
    out = {}
    if g: out["gender"] = [x for x in "mfn" if x in g]
    if n: out["number"] = [x for x in ("sg", "pl") if x in n]
    return out
def test():
    S = lambda t, s, p=False: agree(signs(t, s, p), p)
    assert S("Шевченко Тарас Григорович", "Тара́с Григо́рович Шевче́нко (9 березня 1814 — 10 березня 1861) — український поет, прозаїк.", True) == {"gender": ["m"], "number": ["sg"]}
    assert S("Леся Українка", "Леся Українка (справжнє ім'я — Лариса Косач) — українська письменниця.", True) == {"gender": ["f"], "number": ["sg"]}
    assert S("Косач Лариса Петрівна", "Лариса Косач — український діяч.", True) == {}                     # the signs disagree: not known
    assert S("Кобзар (збірка)", "«Кобзар» — збірка поетичних творів.") == {"gender": ["m", "f"], "number": ["sg"]}
    assert S("Франція", "Франція — держава на заході Європи.") == {"gender": ["f"], "number": ["sg"]} and S("Карпати", "Карпати — гірська система.") == {"gender": ["f"], "number": ["sg", "pl"]}
    assert S("Чорне море", "Чорне море — внутрішнє море.") == {"gender": ["n"], "number": ["sg"]} and S("Запоріжжя", "Запоріжжя — місто в Україні.") == {"gender": ["n"], "number": ["sg"]}
    assert S("Тіні забутих предків (фільм)", "«Тіні забутих предків» — український художній фільм.") == {"gender": ["m"], "number": ["sg", "pl"]} and S("Сіль", "") == {}
    print("wiki_referent: the tool holds")
if __name__ == "__main__":
    if len(sys.argv) < 4: test(); sys.exit()
    import typed, wiki
    from kb import KB
    from common import stem, WORD
    from wiki_school import guess, ownerof
    d, tokp, out = sys.argv[1:4]; kb = KB(d, tokp); c = wiki.desk(d); t0 = time.time(); SURE = 0.8; OW = {}; kw = {}; have = {}
    for c_, o in c.execute("select concept, owner from owner"): OW.setdefault(c_, []).append(o)
    for x, o, lp in c.execute("select stem, owner, lp from kindword"): kw.setdefault(x, {})[o] = lp
    prior = dict(c.execute("select owner, lp from kindprior"))
    for a, f in c.execute("select art, concept from know"): have.setdefault(a, set()).add(f)
    idx, tstems, _ = kb.titleindex(); n = 0; kinds = {}; said = {}; both = [0, 0]
    with open(out, "w", encoding="utf-8") as o:
        for a, sid, title, p0, np_ in kb.c.execute("select id, sid, title, p0, np from art").fetchall():
            s = kb.sents(p0) if np_ else []; s = s[0] if s else ""; who = ownerof(have[a], OW) if a in have else None
            if who is None and s:
                w, pr = guess(set(stem(y) for y in WORD.findall(s)[:40]) - set(tstems[a]), kw, prior); who = w if pr >= SURE else None
            k = KIND.get(who); sg = signs(title, s, k == "person"); ag = agree(sg, k == "person")
            if k == "person" and "definition" in sg and "patronymic" in sg: both[0] += 1; both[1] += sg["definition"][0] == sg["patronymic"][0]
            if not k and not ag: continue
            r = {"type": "referent", "thing": sid, "lang": "uk", **({"kinds": [k]} if k else {}), **({"agree": ag} if ag else {})}
            o.write(typed.event(f"referent:{sid}", "teacher", r, by="wiki_referent")); n += 1; kinds[k or "-"] = kinds.get(k or "-", 0) + 1
            for g in ag.get("gender", ["?"]): said[g] = said.get(g, 0) + 1
    print(f"{out}: {n} referents; what they are: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items(), key=lambda x: -x[1])) + "; genders said: " + ", ".join(f"{k} {v}" for k, v in sorted(said.items())))
    print(f"  a person with a patronymic and a definition: {both[0]}; the two signs agree in {both[1] / max(1, both[0]):.1%}  [{time.time() - t0:.0f} s]")
