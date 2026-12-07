# utter.py - the reader of a user's words: Ukrainian in, a reading without a language out. The teacher's side.
#
# "Іра поклала ключ у шухляду." -> a thing is said to be at a place: {"concept": "місце", "subject": the key,
# "value": the drawer, "way": "у"}. The core (kb/talk.py) knows no word of this: it gets the reading, finds which
# things of the talk are meant, and keeps the fact (kb/own.py). What a user may say first: docs/talk.md.
#
# How a saying is read:
#   1. words    every word gets ALL its readings from a dictionary of forms (pymorphy3 with the Ukrainian dictionary):
#               the first form, the part of speech, the case, the gender, the number. "ключ" is the nominative or the
#               accusative: both are kept, nothing is guessed here.
#   2. groups   a noun with what stands by it ("мого кота", "синю ручку", "ключ від гаража"), a preposition with
#               its noun ("у шухляду"), a number ("двадцять п'ять"), a verb, a word that asks ("де").
#   3. a sense  the teacher wrote the senses once (teacher/senses.jsonl): which verbs say it, which case each of its
#               parts stands in. "покласти": the thing in the accusative, the place after "в" in the accusative, the
#               one who did it in the nominative and agreeing with the verb. The order of words is not in a sense:
#               "У шухляду ключ поклала Іра" is read by the same sense.
#   4. whole    a saying is read only when every word of it found its place in one sense. A word left over ("не",
#               "хотіла", "якщо") means the saying says something else, and the reader says it did not read it.
#               It never reads a half.
# When the cases allow two ways to give the parts their places, both readings are given, and the core chooses.
#
# The dictionary (from VESUM) is under CC BY-NC-SA 4.0: not for commercial use (results/reader.txt).
#
# usage: python3 -I teacher/utter.py                     the self-test
#        python3 -I teacher/utter.py "Іра поклала ключ у шухляду."     how a saying is read
import sys, os, re, json, itertools, copy
import pymorphy3
HERE = os.path.dirname(os.path.abspath(__file__))
TOK = re.compile(r"[^\W\d_]+(?:[’'ʼ\-][^\W\d_]+)*|\d+|[^\s\w]")
CASES = ("nomn", "gent", "datv", "accs", "ablt", "loct"); GENDERS = {"masc": "m", "femn": "f", "neut": "n"}; CLOSED = ("NPRO", "PREP", "PRCL", "CONJ", "NUMR", "INTJ")
ME = ("я", "ми"); THEY = ("він", "вона", "воно", "вони"); MINE = ("мій", "наш"); ADV = ("там", "тут", "туди", "сюди"); ASK = ("де", "куди", "як", "скільки", "який")
PREP = {"із": "з", "зі": "з", "у": "в", "ув": "в"}     # one preposition written in several ways
words = lambda text: [re.sub("[’ʼ`]", "'", t) for t in TOK.findall(text)]
def without(text, phrases):                          # the sentence without the phrases that say nothing ("до речі")
    for p in phrases: text = re.sub(r"(?i)\b" + re.escape(p) + r"\b,?", " ", text)
    return text
class Reader:
    def __init__(s, senses=None):
        s.m = pymorphy3.MorphAnalyzer(lang="uk"); s.senses = []; s.void = set(); s.num = {}; s.units = {}; s.says = {}
        for l in open(senses or os.path.join(HERE, "senses.jsonl"), encoding="utf-8"):
            r = json.loads(l)
            if "sense" in r: s.senses.append(r)
            elif "void" in r: s.void |= set(r["void"]); s.phrases = r.get("phrases", [])
            elif "numbers" in r: s.num.update(r["numbers"])
            elif "units" in r: s.units.update(r["units"])
            elif "say" in r: s.says.update(r["say"])
    def word(s, t, first):                           # a word -> its readings: (the first form, the part of speech, the marks of the form, is it a proper name)
        R = []
        for p in s.m.parse(t):
            g = set(p.tag.grammemes)
            if "voct" in g: continue                 # nobody is called to in the first scope
            if p.tag.POS == "NOUN" and not g & set(CASES): g.add("nomn")          # the dictionary leaves the case out of some first forms ("ключ")
            R.append((p.normal_form, p.tag.POS or ("NUMR" if "NUMR" in g else "?"), frozenset(g), bool(g & {"Name", "Surn", "Patr"})))
        closed = [r for r in R if r[1] in CLOSED]
        if closed: return closed                     # "мені" is the pronoun, not a form of a rare noun; "три" is the number
        if t[0].isupper() and not first:             # a capital inside a sentence: a name
            R = [r for r in R if r[1] == "NOUN"] or R; R.sort(key=lambda r: (not r[3], "Surn" in r[2]))
        elif not t[0].isupper(): R = [r for r in R if not r[3] and "Abbr" not in r[2]] or R
        R.sort(key=lambda r: "Pltm" not in r[2])    # "окуляри" are the glasses before they are several of "окуляр" (the sort keeps the rest in its order)
        return R
    def m_all(s, t):                                 # every reading of a word, the capital letter not looked at
        return [(p.normal_form, p.tag.POS, frozenset(p.tag.grammemes) | ({"nomn"} if p.tag.POS == "NOUN" and not set(p.tag.grammemes) & set(CASES) else set()), False) for p in s.m.parse(t) if "voct" not in p.tag.grammemes]
    def noun(s, T, i):                               # a noun with what stands by it, from the word i -> (the group, the word after it), or None
        mine = False; mods = []; first = i == 0
        while i < len(T) and any(r[0] in MINE or r[0] == "свій" for r in s.word(T[i], first) if r[1] == "NPRO"): mine = mine or any(r[0] in MINE for r in s.word(T[i], first)); i += 1
        adj = lambda j: [r for r in s.m_all(T[j]) if r[1] == "ADJF"]     # "Срібна каблучка", "у Липовій Луці": a word that may be an adjective, before a noun it agrees with in case
        while i + 1 < len(T) and adj(i) and any(r[1] in ("NOUN", "ADJF") and r[2] & set(CASES) & {c for a in adj(i) for c in a[2]} for r in s.m_all(T[i + 1])) and (i == 0 or not T[i][0].isupper() or T[i + 1][0].isupper()):
            mods.append(adj(i)[0]); i += 1
        if i >= len(T): return None
        R = s.word(T[i], i == 0); pro = [r for r in R if r[1] == "NPRO" and r[0] in ME + THEY]
        if pro and not mine and not mods:
            g = {"how": "speaker" if pro[0][0] in ME else "pronoun", "heads": pro, "said": T[i], "mods": [], "mine": False, "cap": False}
            if g["how"] == "pronoun" and i + 1 < len(T) and any(r[1] in ("NOUN", "ADJF") for r in s.word(T[i + 1], False)) and any(c in r[2] for r in pro for c in ("gent",)) and not any(r[1] in ("PREP", "VERB") for r in s.word(T[i + 1], False)): return "other"   # "її сумка": whose it is, of a third one - not of the first scope
            return g, i + 1
        heads = [r for r in R if r[1] == "NOUN"]
        if not heads: return None
        return {"how": "noun", "heads": heads, "said": T[i], "mods": mods, "mine": mine, "cap": T[i][0].isupper() and (i > 0 or any(r[3] for r in heads)), "pps": []}, i + 1
    def groups(s, T, pick):                          # the words of a sentence -> its groups, or None when a word has no place. pick: which reading a word of two natures takes
        G = []; i = 0; k = 0
        while i < len(T):
            t = T[i]; low = t.lower()
            if not (t[0].isalnum()): i += 1; continue                 # a comma, a dash, a quote
            if t.isdigit(): G.append(("num", int(t))); i += 1; continue
            R = s.word(t, i == 0); lem = {r[0] for r in R}; pos = {r[1] for r in R}
            if low in s.void or lem <= s.void: i += 1; continue
            if low in s.num or lem & set(s.num):
                v = 0
                while i < len(T) and (T[i].lower() in s.num or {r[0] for r in s.word(T[i], False)} & set(s.num)):
                    w = T[i].lower(); v += s.num[w] if w in s.num else s.num[next(iter({r[0] for r in s.word(T[i], False)} & set(s.num)))]; i += 1
                G.append(("num", v)); continue
            if low in ASK or lem & {"який"}: G.append(("q", low if low in ASK else "який")); i += 1; continue
            if low in ADV: G.append(("adv", low)); i += 1; continue
            if "PREP" in pos:
                nx = s.noun(T, i + 1)
                if not nx or nx == "other": return None
                G.append(("pp", PREP.get(low, low), nx[0], low)); i = nx[1]; continue
            verb = [r for r in R if r[1] in ("VERB", "INFN")]; nominal = any(r[1] in ("NOUN", "ADJF", "NPRO") for r in R)
            if verb and nominal:                     # a word of two natures ("має"): both ways are tried
                as_verb = pick[k] if k < len(pick) else True; k += 1
                if not as_verb: verb = []
            if verb: G.append(("verb", verb)); i += 1; continue
            nx = s.noun(T, i)
            if not nx or nx == "other": return None
            if nx[0]["how"] == "noun" and any(r[0] in u for r in nx[0]["heads"] for u in s.units.values()) and G and (G[-1][0] == "num" or any(x == ("q", "скільки") for x in G)): G.append(("unit", {r[0] for r in nx[0]["heads"]})); i = nx[1]; continue
            G.append(("np", nx[0])); i = nx[1]
        return G, k
    def mention(s, g, cases):                        # a group that stands in one of these cases -> a mention for the core, or None
        H = [r for r in g["heads"] if r[2] & set(cases)] if cases else list(g["heads"])
        if not H: return None
        gen = sorted({GENDERS[x] for r in H for x in r[2] if x in GENDERS}); num = sorted({"pl" if "plur" in r[2] else "sg" for r in H})
        agree = {**({"gender": gen} if gen and num != ["pl"] else {}), "number": num}
        if g["how"] != "noun": return {"how": g["how"], "agree": agree if g["how"] == "pronoun" else {}, "said": g["said"]}
        names = list(dict.fromkeys(r[0] for r in H)); h = H[0]; proper = g["cap"] and (h[3] or not any(not r[3] for r in H) or True) and g["cap"]
        mods = [m[0] for m in g["mods"]] + [p + " " + x["heads"][0][0] for p, x, _ in g["pps"]]
        label = " ".join([(lambda w: w.capitalize() if proper else w)(s.shape(m[0], "ADJF", {"nomn"} | ({x for x in h[2] if x in GENDERS} if "plur" not in h[2] else {"plur"}))) for m in g["mods"]] + [h[0].capitalize() if proper else h[0]] + [w + " " + x["said"].lower() for _, x, w in g["pps"]])
        return {"how": "noun", "names": names, "mods": mods, "label": label, "agree": agree, "mine": g["mine"], "proper": bool(proper), "anim": any("anim" in r[2] for r in H), "said": g["said"]}
    def shape(s, lemma, pos, marks):                 # a word in the form asked for; itself when the dictionary cannot
        for p in s.m.parse(lemma):
            if p.tag.POS == pos or pos is None:
                f = p.inflect(set(marks))
                if f: return f.word
        return lemma
    def agrees(s, V, g):                             # may the group be the one the verb speaks of? (the gender and the number of a past form, the number of a present one)
        if not V: return True
        for v in V:
            for r in g["heads"]:
                if "nomn" not in r[2]: continue
                if g["how"] == "speaker":
                    if ("plur" in v[2]) == (r[0] == "ми") or "past" in v[2]: return True
                    continue
                pl = "plur" in r[2]
                if pl != ("plur" in v[2]): continue
                if "past" in v[2] and not pl and not ({x for x in r[2] if x in GENDERS} & v[2] or not {x for x in r[2] if x in GENDERS}): continue
                if "1per" in v[2] or "2per" in v[2]: continue
                return True
        return False
    def attach(s, G):                                # a group "with what / from what / for what" right after a noun may say which thing it is ("значок із лисом"), or stand for itself: every way
        idx = [i for i in range(1, len(G)) if G[i][0] == "pp" and G[i - 1][0] in ("np", "pp") and G[i][2]["how"] == "noun" and (G[i - 1][1] if G[i - 1][0] == "np" else G[i - 1][2])["how"] == "noun"]
        for mask in itertools.product((True, False), repeat=len(idx)):
            H = copy.deepcopy(G); out = []; last = None
            for i, g in enumerate(H):
                if i in idx and mask[idx.index(i)] and last is not None: last["pps"].append((g[1], g[2], g[3])); last = g[2]; continue
                out.append(g); last = g[1] if g[0] == "np" else g[2] if g[0] == "pp" else None
            yield out
    def clause(s, text):                             # one sentence -> its readings (docs/talk.md): [] when it is not of the first scope
        T = words(text); asks = text.rstrip().endswith("?"); out = []
        if any(t.lower() in ("не", "ні", "ані") for t in T): return []          # a denial is not read in the first scope
        for pick in itertools.product((True, False), repeat=3):
            got = s.groups(T, pick)
            if not got or any(not p for p in pick[got[1]:]): continue          # the same choice counted once
            for G in s.attach(got[0]):
                for r in s.senses_of(G, asks, text):
                    if r not in out: out.append(r)
        return out
    def senses_of(s, G, asks, text):                 # the groups of a sentence -> the readings the senses of the teacher give them
        V = [g[1] for g in G if g[0] == "verb"]; Q = [g[1] for g in G if g[0] == "q"]; N = [g[1] for g in G if g[0] == "np"]; P = [g for g in G if g[0] == "pp"]; A = [g[1] for g in G if g[0] == "adv"]; num = [g[1] for g in G if g[0] == "num"]; unit = [g[1] for g in G if g[0] == "unit"]
        if len(V) > 1 or len(Q) > 1: return
        if asks and not Q and not V and not P and not A and not num and len(N) == 1:      # "А телефон?": the question before, of another thing
            m = s.mention(N[0], None)                # "Ключ у шухляді?" asks whether, not where: a group that could be a place does not say which thing it is here
            if m and not any(p in (S.get("value") or {}).get("pp", {}) for p, _, _ in N[0].get("pps", []) for S in s.senses): yield {"act": "ask", "concept": None, "subject": m, "sense": "again"}
            return
        for S in s.senses:
            if (S["act"] == "ask") != bool(Q) or (Q and Q[0] not in S["q"]) or (S["act"] != "ask" and asks): continue
            Vr = [r for r in V[0] if r[0] in S["verbs"] and set(S.get("verb", [])) <= r[2]] if V else []
            if (V and not Vr) or (not V and not S.get("noverb")): continue
            val = S.get("value") or {}; N2 = list(N); P2 = [x for x in P if not (x[1] in S.get("with", {}) and x[1] not in val.get("pp", {}) and s.mention(x[2], S["with"][x[1]]))]; preset = None
            if S.get("noun"):                        # a sense said by a noun: "ім'я мого кота", "яке в мене ім'я"
                mk = [g for g in N2 if g["how"] == "noun" and any(r[0] in S["noun"] for r in g["heads"])]
                if len(mk) != 1: continue
                N2.remove(mk[0]); preset = {"how": "speaker", "agree": {}, "said": mk[0]["said"]} if mk[0]["mine"] else None
            if S.get("subject_pp") and not preset:
                sp = [x for x in P2 if x[1] in S["subject_pp"]]
                if len(sp) == 1:
                    preset = s.mention(sp[0][2], S["subject_pp"][sp[0][1]])
                    if preset: P2.remove(sp[0])
            if bool(num) != ("num" in val) or len(num) > 1: continue
            if unit and not ("num" in val or S.get("unit")): continue
            if unit and not unit[0] & set(s.units.get(S["concept"], ())): continue
            if S.get("unit") and not unit: continue
            place = None
            if "pp" in val or "adv" in val:
                if len(P2) + len(A) != 1: continue
                if P2:
                    m = s.mention(P2[0][2], val.get("pp", {}).get(P2[0][1], ())) if P2[0][1] in val.get("pp", {}) else None
                    if not m: continue
                    place = (m, P2[0][3])
                elif A[0] in val.get("adv", ()): place = ({"how": "place", "agree": {}, "said": A[0]}, A[0])
                else: continue
            elif P2 or A: continue
            roles = ([] if preset else ["subject"]) + (["name"] if "name" in val else [])
            ways = list(itertools.permutations(range(len(N2)), len(roles))) if len(N2) >= len(roles) else []
            if S.get("omit") and roles == ["subject"]: ways.append(None)       # the thing is left out: "Поклала в шухляду."
            for use in ways:
                if use is None: sub = {"how": "omitted", "agree": {}, "said": ""}; rest = N2; name = None
                else:
                    sub = preset or s.mention(N2[use[0]], S["subject"]); name = None
                    if not sub: continue
                    if "name" in val:
                        g = N2[use[-1]]; mn = s.mention(g, val["name"])
                        if not mn or mn["how"] != "noun": continue
                        name = g["said"] if any("nomn" in r[2] for r in g["heads"]) else mn["names"][0].capitalize()
                    rest = [N2[j] for j in range(len(N2)) if j not in use]
                if len(rest) > 1 or (rest and not S.get("agent")) or (rest and not s.agrees(Vr, rest[0])): continue     # the one left is the one who did it
                if S.get("agree") and Vr and use and not preset and not s.agrees(Vr, N2[use[0]]): continue
                r = {"act": S["act"], "concept": S.get("concept"), "subject": sub, "sense": S["sense"]}
                if S["act"] == "tell": r["value"] = {"thing": place[0]} if place else {"text": name} if name else {"number": str(num[0])}
                if place: r["way"] = place[1]
                yield r
    def spoken(s, text):                             # the things a sentence speaks of, whatever it says of them: a sentence that was not read still brings them into the talk
        T = words(text); out = []; i = 0
        while i < len(T):
            nx = s.noun(T, i) if T[i][0].isalpha() and T[i].lower() not in s.void and not any(r[1] in CLOSED and r[0] not in ME + THEY + MINE for r in s.word(T[i], i == 0)) else None
            if nx and nx != "other" and nx[0]["how"] == "noun":
                m = s.mention(nx[0], None)
                if m and not any(r[1] in ("VERB", "INFN") for r in s.word(T[i], i == 0)): out.append(m)
                i = nx[1]
            else: i += 1
        return out
    def read(s, text):                               # the words of a turn -> [{"said": a sentence, "alts": its readings, "spoken": the things it speaks of when it was not read}]
        out = []
        for x in re.findall(r"[^.!?…]+[.!?…]*", without(text, s.phrases)):
            if not x.strip(" .!?…,"): continue
            a = s.clause(x)
            if not a:                                # two things done, said in one sentence ("забрала ручку й поклала на канапу"): each half is read by itself
                T = words(x); verb = lambda ws: any(any(r[1] in ("VERB", "INFN") for r in s.word(w, False)) for w in ws if w[0].isalpha())
                for k, t in enumerate(T):
                    if t.lower() in ("і", "й", "та", "а") and verb(T[:k]) and verb(T[k + 1:]):
                        l, r = " ".join(T[:k]), " ".join(T[k + 1:]); la, ra = s.clause(l + "."), s.clause(r + ("?" if x.rstrip().endswith("?") else "."))
                        if la and ra: out += [{"said": l, "alts": la}, {"said": r, "alts": ra}]; a = None; break
                if a is None: continue
            out.append({"said": x.strip(), "alts": a, **({} if a else {"spoken": s.spoken(x)})})
        return out
    def say(s, concept, value, way=None):            # what holds -> the words of the answer
        if concept in s.says and PREP.get(way, way) in s.says[concept]:
            prep, case = s.says[concept][PREP.get(way, way)]; prep = prep or way; W = value.split(); k = next((i for i, w in enumerate(W) if i and any(r[1] == "PREP" for r in s.word(w, False))), len(W))     # what says which thing it is stays as it was said
            return " ".join([prep] + [s.shape(w, None, {case}) if w.islower() else s.shape(w.lower(), "NOUN", {case}).capitalize() for w in W[:k]] + W[k:]).replace(prep[0], prep[0].upper(), 1)
        return value if not way else f"{way} ({value})"
def selftest():
    R = Reader(); A = lambda t: [x for c in R.read(t) for x in c["alts"]]; one = lambda t: (lambda a: (a[0]["concept"], a[0]["subject"].get("label") or a[0]["subject"]["how"], (a[0].get("value") or {}).get("text") or (a[0].get("value") or {}).get("number") or ((a[0].get("value") or {}).get("thing") or {}).get("label")) if len(a) == 1 else len(a))(A(t))
    assert one("Іра поклала ключ у шухляду.") == ("місце", "ключ", "шухляда") and one("У шухляду ключ поклала Іра.") == ("місце", "ключ", "шухляда") and one("Ключ лежить на столі.") == ("місце", "ключ", "стіл")
    assert one("Іра поклала його в шухляду.") == ("місце", "pronoun", "шухляда") and one("Поклала в шухляду.") == ("місце", "omitted", "шухляда") and one("Ключ у сумці.") == ("місце", "ключ", "сумка") and one("Я переклав його в сумку.") == ("місце", "pronoun", "сумка")
    assert one("Мого кота звати Мурчик.") == ("ім'я", "кіт", "Мурчик") and one("Мою сестру звуть Зоряна.") == ("ім'я", "сестра", "Зоряна") and one("Мене звати Олег.") == ("ім'я", "speaker", "Олег")
    assert one("Мені 30 років.") == ("вік", "speaker", "30") and one("Олі двадцять п'ять.") == ("вік", "Оля", "25") and one("Моєму коту три роки.") == ("вік", "кіт", "3")
    assert one("Де ключ?") == ("місце", "ключ", None) and one("Де він?") == ("місце", "pronoun", None) and one("Як звати мого кота?") == ("ім'я", "кіт", None) and one("Скільки мені років?") == ("вік", "speaker", None) and one("А телефон?") == (None, "телефон", None)
    for t in ("Петро не поклав книжку в рюкзак.", "Дарина хотіла покласти телефон на полицю.", "Оля дала Ірі ключ.", "Ні, не в шухляду, а в сумку.", "Ключ у шухляді?", "Якщо ключ у шухляді, скажи.", "Ключ лежав на столі."): assert A(t) == [], (t, A(t))
    assert A("Синю ручку Оля поклала на полицю.")[0]["subject"]["label"] == "синя ручка" and A("Ключ від гаража лежить у шафі.")[0]["subject"]["label"] == "ключ від гаража"
    assert R.say("місце", "шухляда", "у") == "У шухляді" and R.say("місце", "стіл", "під") == "Під столом" and R.say("ім'я", "Мурчик") == "Мурчик" and R.say("місце", "Оля", "біля") == "Біля Олі" and R.say("місце", "синя сумка", "в") == "В синій сумці"
    assert one("Скільки років Олі?") == ("вік", "Оля", None) and one("Куди Іра поклала ключ?") == ("місце", "ключ", None) and one("Окуляри лежать на тумбочці.") == ("місце", "окуляри", "тумбочка") and one("Її звати Леся.") == ("ім'я", "pronoun", "Леся")
    print("utter: the reader holds")
if __name__ == "__main__":
    if len(sys.argv) < 2: selftest(); sys.exit()
    R = Reader()
    for t in sys.argv[1:]:
        for c in R.read(t):
            print(c["said"]); [print("   ", json.dumps(a, ensure_ascii=False)) for a in c["alts"]] or print("    not read")
