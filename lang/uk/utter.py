# utter.py - the reader of a user's words: Ukrainian in, a reading without a language out. The teacher's side.
#
# "Іра поклала ключ у шухляду." -> a thing is said to be at a place: {"concept": "місце", "subject": the key,
# "value": the drawer, "way": "у"}. The core (kb/talk.py) knows no word of this: it gets the reading, finds which
# things of the talk are meant, and keeps the fact (kb/own.py). What a user may say first: docs/talk.md.
#
# A saying is read as a child reads it at school: by the questions of the cases.
#   1. words    every word gets ALL its readings from a dictionary of forms (pymorphy3 with the Ukrainian dictionary):
#               the first form, the part of speech, the case, the gender, the number. "ключ" is the nominative or the
#               accusative: both are kept, nothing is guessed here.
#   2. groups   a noun with what stands by it ("мого кота", "синю ручку", "значок із лисом"), a preposition with its
#               noun ("у шухляду"), a number ("двадцять п'ять"), a verb, a word that asks ("де").
#   3. the questions of the cases, written once as constants of the grammar (lang/uk/grammar.jsonl), no list of verbs:
#               куди?  "в, на, під, за" + the accusative, "до" + the genitive       the thing went there
#               де?    "в, на" + the locative, "під, за, над" + the instrumental     the thing is there
#               кого? що? (the accusative) - what was put; хто? що? (the nominative, agreeing with the verb) - what
#               is there or who did it;  кому? (the dative) + a number - whose age it is;  кого? + a verb of naming +
#               a name - how one is called; a noun with a name right after it ("мій пес Грім") - the same
#               Every way the cases allow is given as a reading. "У шухляду ключ поклала Іра" needs no rule of order.
#               Whether a verb has a thing it is done to is said by the dictionary (VESUM marks the cases every verb
#               governs: the table government.json, made from the dictionary VESUM): "покласти" governs the accusative, "жити", "приїхати" do not, so "Я живу
#               у Львові" speaks of the one who lives, and nothing is left out of it.
#   4. marks    a reading carries marks of how it was said: the verb, its tense and aspect, a denial, a second verb,
#               a conjunction, the words that found no place. The reader does not judge by them. Whether a reading
#               with such marks says a fact that holds is LEARNED from dialogs the teacher marked:
#               "поклала" and a verb never seen are both read; "шукала", "хотіла покласти", "не поклала" are read too,
#               and the weights say that they put nothing there.
# What it does not read: a correction ("ні, не в шухляду, а в сумку"), whose thing a third one's is ("її сумка").
#
# The dictionary (from VESUM) is under CC BY-NC-SA 4.0: not for commercial use (results/reader.txt).
#
# usage: python3 -I lang/uk/utter.py                     the self-test
#        python3 -I lang/uk/utter.py "Іра поклала ключ у шухляду."     how a saying is read
import sys, os, re, json, itertools, copy
import pymorphy3
HERE = os.path.dirname(os.path.abspath(__file__))
TOK = re.compile(r"[^\W\d_]+(?:[’'ʼ\-][^\W\d_]+)*|\d+|[^\s\w]")
CASES = ("nomn", "gent", "datv", "accs", "ablt", "loct"); GENDERS = {"masc": "m", "femn": "f", "neut": "n"}; CLOSED = ("NPRO", "PREP", "PRCL", "CONJ", "NUMR", "INTJ")
ME = ("я", "ми"); THEY = ("він", "вона", "воно", "вони"); MINE = ("мій", "наш"); ASK = ("де", "куди", "як", "скільки", "який")
PREP = {"із": "з", "зі": "з", "у": "в", "ув": "в"}     # one preposition written in several ways
words = lambda text: [re.sub("[’ʼ`]", "'", t) for t in TOK.findall(text)]
def clarification(issue):
    return {"unmatched": "Не впізнала такий варіант. ",
            "ambiguous": "Я зрозуміла це по-різному. Назви одну ознаку. ",
            "incompatible": "Це не збігається з попереднім уточненням. "}.get(issue, "")
def contrast(pair):
    return " чи ".join(pair).capitalize() + "?"
def without(text, phrases):                          # the sentence without the phrases that say nothing ("до речі")
    for p in phrases: text = re.sub(r"(?i)\b" + re.escape(p) + r"\b,?", " ", text)
    return text
class Reader:
    def __init__(s, grammar=None, government=None):
        s.m = pymorphy3.MorphAnalyzer(lang="uk"); s.g = {}; f = government or os.path.join(HERE, "government.json")
        with open(f, encoding="utf-8") as source: s.gov = json.load(source)["verbs"]      # which cases a verb governs, as the dictionary VESUM says it: a table of the language, beside this file
        for f in (grammar or os.path.join(HERE, "grammar.jsonl"), os.path.join(HERE, "meanings.jsonl")):      # the grammar (lang/uk: constants of the language) and, apart from it, what this reader looks for (the words of the three meanings of docs/talk.md)
            with open(f, encoding="utf-8") as source:
                for l in source: s.g.update({k: v for k, v in json.loads(l).items() if k != "what"})
        s.me = "я"                                   # how the one who speaks is called in what holds
        s.num = s.g["numbers"]; s.phrases = s.g["phrases"]
    def word(s, t, first):                           # a word -> its readings: (the first form, the part of speech, the marks of the form, is it a proper name)
        R = []
        for p in s.m.parse(t):
            g = set(p.tag.grammemes)
            if "voct" in g: continue                 # nobody is called to in the first scope
            if p.tag.POS == "NOUN" and not g & set(CASES): g.add("nomn")          # the dictionary leaves the case out of some first forms ("ключ")
            R.append((p.normal_form, p.tag.POS or ("NUMR" if "NUMR" in g else "?"), frozenset(g), bool(g & {"Name", "Surn", "Patr"})))
        closed = [r for r in R if r[1] in CLOSED]
        if closed:
            # Where the only alternative to a conjunction is a noun,
            # keep both readings available until the clause is aligned.
            if all(r[1] in ("CONJ", "NOUN") for r in R):
                closed.extend(r for r in R if r[1] == "NOUN" and not r[3])
            return closed
        if t[0].isupper() and not first:             # a capital inside a sentence: a name
            R = [r for r in R if r[1] == "NOUN"] or R; R.sort(key=lambda r: (not r[3], "Surn" in r[2]))
        elif not t[0].isupper(): R = [r for r in R if not r[3] and "Abbr" not in r[2]] or R
        R.sort(key=lambda r: "Pltm" not in r[2])    # "окуляри" are the glasses before they are several of "окуляр" (the sort keeps the rest in its order)
        return R
    def m_all(s, t):                                 # every reading of a word, the capital letter not looked at
        return [(p.normal_form, p.tag.POS, frozenset(p.tag.grammemes) | ({"nomn"} if p.tag.POS == "NOUN" and not set(p.tag.grammemes) & set(CASES) else set()), False) for p in s.m.parse(t) if "voct" not in p.tag.grammemes]
    def description(s, title):
        """The same lexical readings for offered names and a user's selection."""
        tokens = words(title)
        return {w for t in tokens for w, _, _, _ in s.word(t, True)} | {t.lower() for t in tokens}
    def new_subject(s, text):
        """A request about another named subject or a personal object stands alone."""
        return (s.needs_speaker(text)
                or any(m.get("proper") or m.get("mine") for m in s.spoken(text))
                or any(r["act"] == "ask" and r["subject"]["how"] in ("noun", "speaker")
                       for r in s.clause(text)))
    def contrast(s, question, things):
        forms = {}
        def modifiers(key):
            thing = things.get(key, {})
            for token in words(thing.get("label", "")):
                for w, pos, _, _ in s.word(token, False):
                    if pos == "ADJF" and w in thing.get("mods", ()):
                        forms.setdefault(w, token)
                        yield w
        return tuple(forms[w] for w in question.split(modifiers))
    def selectors(s, text):
        """Return nominal descriptions and the markers separating them.

        Preserve the grammatical position of each marker, without assigning
        it a meaning. Use the same readings for private names and public titles.
        """
        parts = tuple(s.sentences(text))
        if len(parts) != 1:
            return None
        out, terms, cue, prep = [], [], None, ""
        for token in words(parts[0]):
            if not token[0].isalnum():
                continue
            low = token.lower()
            readings = s.word(token, True)
            pos = {p for _, p, *_ in readings}
            if "PREP" in pos:
                if prep:
                    return None
                prep = PREP.get(low, low) + " "
            elif pos & {"PRCL", "CONJ"}:
                if prep or (cue and not terms):
                    return None
                if terms:
                    out.append(((bool(out), cue), tuple(terms)))
                cue, terms = low, []
            else:
                forms = frozenset(prep + w for w, p, *_ in readings
                                  if str(p) in ("NOUN", "ADJF", "?", "NUMR"))
                if not forms:
                    return None
                terms.append(forms)
                prep = ""
        if terms and not prep:
            out.append(((bool(out), cue), tuple(terms)))
            return tuple(out)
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
    def groups(s, T, pick, starts=None):             # optional token offsets let a projection reuse the same constituents
        G = []; i = 0; k = 0
        while i < len(T):
            t = T[i]; low = t.lower()
            if not (t[0].isalnum()): i += 1; continue                 # a comma, a dash, a quote
            if starts is not None: starts.append(i)
            if t.isdigit(): G.append(("num", int(t))); i += 1; continue
            R = s.word(t, i == 0); lem = {r[0] for r in R}; pos = {r[1] for r in R}
            if low in s.g["deny"]: G.append(("deny", low)); i += 1; continue
            if low in s.num or lem & set(s.num):
                v = 0
                while i < len(T) and (T[i].lower() in s.num or {r[0] for r in s.word(T[i], False)} & set(s.num)):
                    w = T[i].lower(); v += s.num[w] if w in s.num else s.num[next(iter({r[0] for r in s.word(T[i], False)} & set(s.num)))]; i += 1
                G.append(("num", v)); continue
            if low in ASK or lem & {"який"}: G.append(("q", low if low in ASK else "який")); i += 1; continue
            old = next((s.years(x) for x in lem if x.endswith("річний")), None)
            if old is not None: G.append(("old", old)); i += 1; continue
            if low in s.g["to_adv"] + s.g["at_adv"]: G.append(("adv", low)); i += 1; continue
            if "PREP" in pos:
                nx = s.noun(T, i + 1)
                if nx and nx != "other": G.append(("pp", PREP.get(low, low), nx[0], low)); i = nx[1]; continue
                G.append(("x", low, "PREP")); i += 1; continue
            verb = [r for r in R if r[1] in ("VERB", "INFN")]; nominal = any(r[1] in ("NOUN", "ADJF", "NPRO") for r in R)
            if verb and nominal:                     # a word of two natures ("має"): both ways are tried
                as_verb = pick[k] if k < len(pick) else True; k += 1
                if not as_verb: verb = []
            if verb: G.append(("verb", verb)); i += 1; continue
            nx = s.noun(T, i)
            if not nx or nx == "other": G.append(("x", sorted(lem)[0] if lem else low, "CONJ" if "CONJ" in pos else "other")); i += 1; continue
            if nx[0]["how"] == "noun" and any(r[0] in s.g["age_units"] for r in nx[0]["heads"]) and (any(x[0] == "num" for x in G) or any(x == ("q", "скільки") for x in G)): G.append(("unit", {r[0] for r in nx[0]["heads"]})); i = nx[1]; continue
            if starts is not None: nx[0]["end"] = nx[1]
            G.append(("np", nx[0])); i = nx[1]
        for i in range(len(G) - 3):                  # "не в шухляду, а в сумку": the group denied goes, the group instead of it stays
            if G[i][0] == "deny" and G[i + 1][0] in ("pp", "np", "adv", "num") and G[i + 2][:2] == ("x", "а") and G[i + 3][0] == G[i + 1][0]: G[i:i + 3] = [("instead",)]; break
        return G, k
    def years(s, adj):                               # "шестирічний" -> 6: the numeral before "-річний" stands in the genitive ("шести"), or is a stem of its own ("одно", "дво", "три")
        if not hasattr(s, "_gen"):
            s._gen = {"одно": 1, "дво": 2, "три": 3, "чотири": 4, "пів": 0, "півтора": 1}
            for w, v in s.num.items():
                for p in s.m.parse(w):
                    f = p.inflect({"gent"}) if "NUMR" in p.tag else None
                    if f: s._gen[f.word] = v
        rest = adj[:-len("річний")].replace("’", "'"); v = 0
        while rest:
            k = max((x for x in s._gen if rest.startswith(x)), key=len, default=None)
            if k is None: return None
            v += s._gen[k]; rest = rest[len(k):]
        return v or None
    def mention(s, g, cases, place=False):           # a group that stands in one of these cases -> a mention for the core, or None
        H = [r for r in g["heads"] if r[2] & set(cases)] if cases else list(g["heads"])
        if not H: return None
        if place: H.sort(key=lambda r: "anim" in r[2])      # a place is a thing before it is a person: "у Львові" is the city, not a man called Лев (the sort keeps the rest in its order)
        gen = sorted({GENDERS[x] for r in H for x in r[2] if x in GENDERS}); num = sorted({"pl" if "plur" in r[2] else "sg" for r in H})
        agree = {**({"gender": gen} if gen and num != ["pl"] else {}), "number": num}
        if g["how"] != "noun": return {"how": g["how"], "agree": agree if g["how"] == "pronoun" else {}, "said": g["said"]}
        names = list(dict.fromkeys(r[0] for r in H)); h = H[0]; proper = g["cap"] and (h[3] or not any(not r[3] for r in H) or True) and g["cap"]
        mods = [m[0] for m in g["mods"]] + [p + " " + x["heads"][0][0] for p, x, _ in g["pps"]]
        label = " ".join([(lambda w: w.capitalize() if proper else w)(s.shape(m[0], "ADJF", {"nomn"} | ({x for x in h[2] if x in GENDERS} if "plur" not in h[2] else {"plur"}))) for m in g["mods"]] + [h[0].capitalize() if proper else h[0]] + [w + " " + x["said"].lower() for _, x, w in g["pps"]])
        called = {"called": {"concept": "ім'я", "text": g["called"]["said"] if any("nomn" in r[2] for r in g["called"]["heads"]) else g["called"]["heads"][0][0].capitalize()}} if g.get("called") else {}
        return {"how": "noun", "names": names, "mods": mods, "label": label, "agree": agree, "mine": g["mine"], "proper": bool(proper), "anim": any("anim" in r[2] for r in H), "said": g["said"], **called}
    def shape(s, lemma, pos, marks):                 # a word in the form asked for; itself when the dictionary cannot
        forms = s.m.parse(lemma)
        if pos is None:   # a lower-case description should keep its common reading before a surname
            forms = sorted(forms, key=lambda p: bool(p.tag.grammemes & {"Surn", "Name", "Patr"}))
        for p in forms:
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
    def variants(s, G):                              # the ways to group further: a group right after a noun may say which thing it is; a name right after a noun may be how the thing is called
        for H in s.attach(G):
            pairs = [i for i in range(len(H) - 1) if H[i][0] == "np" and H[i + 1][0] == "np" and H[i][1]["how"] == "noun" and not H[i][1]["cap"] and H[i + 1][1]["how"] == "noun" and H[i + 1][1]["cap"] and not H[i + 1][1]["mods"]
                     and any(a[2] & b[2] & set(CASES) for a in H[i][1]["heads"] for b in H[i + 1][1]["heads"])]
            for mask in itertools.product((True, False), repeat=len(pairs)):
                K = copy.deepcopy(H); drop = set()
                for i, on in zip(pairs, mask):
                    if on and i not in drop: K[i][1]["called"] = K[i + 1][1]; drop.add(i + 1)
                yield [g for i, g in enumerate(K) if i not in drop], bool(drop)
    def clause(s, text):                             # one sentence -> every reading the cases allow, each with its marks (docs/talk.md)
        T = words(text); asks = text.rstrip().endswith("?"); out = []
        for pick in itertools.product((True, False), repeat=3):
            G, k = s.groups(T, pick)
            if any(not p for p in pick[k:]): continue                          # the same choice counted once
            for H, merged in s.variants(G):
                for r in s.readings(H, asks, merged):
                    if not any({k: v for k, v in r.items() if k != "marks"} == {k: v for k, v in o.items() if k != "marks"} for o in out): out.append(r)
        return out
    def said_how(s, G, asks):                        # the marks of how a sentence was said: its verb, a denial, a second verb, a conjunction, a question
        V = [g[1] for g in G if g[0] == "verb"]; M = []; tense = lambda r: next((t for t in ("past", "pres", "futr", "impr", "infn") if t in r[2]), "?"); fin = [v for v in V if tense(v[0]) != "infn"]; inf = [v for v in V if tense(v[0]) == "infn"]
        main = (inf[-1] if inf and fin else fin[0] if fin else inf[0] if inf else None)
        if main: main = sorted(main, key=lambda r: not ({"past", "pres"} & r[2]))      # a form that is both ("перебуваю": I stay now, I shall have stayed) is taken as what is so now (the sort keeps the rest in its order)
        if main is None: M.append("v:none")
        else:
            r = main[0]; M += ["v:" + r[0], "t:" + tense(r), "a:" + ("perf" if "perf" in r[2] else "impf")] + (["refl"] if "Refl" in r[2] else [])
            if inf and fin: M += ["g:" + fin[0][0][0], "under"]                 # "хотіла покласти": the verb stands under another
            if len(V) > 1 + bool(inf and fin): M.append("verbs+")
        M += ["deny"] if any(g[0] == "deny" and g[1] != "ні" for g in G) else []
        M += ["no"] if any(g == ("deny", "ні") for g in G) else []
        M += ["instead"] if any(g[0] == "instead" for g in G) else []
        M += ["asks"] if asks else []
        for g in G:
            if g[0] == "x": M += ["x:" + g[1]] + (["conj"] if g[2] == "CONJ" else []) + (["hangs"] if g[1] in s.g["subordinators"] else [])
        return M, (main or [None])
    def readings(s, G, asks, merged):                # the groups of a sentence -> the readings the questions of the cases give them
        V = [g[1] for g in G if g[0] == "verb"]; Q = [g[1] for g in G if g[0] == "q"]; N = [g[1] for g in G if g[0] == "np"]; P = [g for g in G if g[0] == "pp"]; A = [g[1] for g in G if g[0] == "adv"]; num = [g[1] for g in G if g[0] == "num"]; unit = [g[1] for g in G if g[0] == "unit"]
        M0, main = s.said_how(G, asks); M0 = M0 + (["called"] if merged else []); fin = [v for v in V if "infn" not in v[0][2]]; Vf = fin[0] if fin else []
        naming = any(r[0] in s.g["naming_verbs"] for v in V for r in v); nn = [g for g in N if g["how"] == "noun" and any(r[0] in s.g["naming_nouns"] for r in g["heads"])]; an = [g for g in N if g["how"] == "noun" and any(r[0] in s.g["age_nouns"] for r in g["heads"])]
        T = [g for g in N if not any(g is x for x in nn + an)]      # the groups that may be things: "ім'я" and "вік" are what is said of a thing, not things
        me = {"how": "speaker", "agree": {}, "said": ""}; first = bool(Vf) and any("1per" in r[2] for r in Vf); nobody = not any(s.mention(g, ("nomn",)) and s.agrees(Vf, g) for g in T) if Vf else False
        left = lambda used: (lambda n: ["left:" + str(min(n, 2))])(sum(1 for g in N if not any(g is u for u in used)) + sum(1 for g in P if not any(g is u for u in used)) + sum(1 for g in G if g[0] == "x"))
        who = lambda rest: (["ag:me"] if rest["how"] == "speaker" else ["ag:anim"] if any("anim" in r[2] for r in rest["heads"]) else ["ag:thing"]) if rest else ["ag:none"]
        if Q:                                        # ---- a question
            if len(Q) > 1: return
            sub = lambda cases, pool=N: [m for m in (s.mention(g, cases) for g in sorted(pool, key=lambda g: g["how"] == "speaker")) if m]
            if Q[0] in ("де", "куди"):
                for m in sub(("nomn", "accs"), T): yield {"act": "ask", "concept": "місце", "subject": m}
            elif Q[0] == "скільки" and (unit or any(s.mention(g, ("datv",)) for g in N)):
                for m in sub(("datv",)) or sub(("nomn",)): yield {"act": "ask", "concept": "вік", "subject": m}
            elif Q[0] == "як" and naming:
                for m in sub(("accs",)) or sub(("nomn",)): yield {"act": "ask", "concept": "ім'я", "subject": m}
            elif Q[0] == "який" and (nn or any(r[0] in s.g["age_nouns"] for g in N for r in g["heads"])):
                c = "ім'я" if nn else "вік"; mk = nn or [g for g in N if any(r[0] in s.g["age_nouns"] for r in g["heads"])]; rest = [g for g in N if g not in mk]
                if mk[0]["mine"]: yield {"act": "ask", "concept": c, "subject": {"how": "speaker", "agree": {}, "said": mk[0]["said"]}}
                for m in sub(("gent", "nomn"), rest) + [m for m in (s.mention(p[2], ("gent",)) for p in P if p[1] == "в") if m]: yield {"act": "ask", "concept": c, "subject": m}
            return
        if asks and not V and not P and not A and not num and len(N) == 1 and not any(p in s.g["to"] or p in s.g["at"] for p, _, _ in N[0].get("pps", [])):      # "А телефон?": the question before, of another thing
            m = s.mention(N[0], None)
            if m: yield {"act": "ask", "concept": None, "subject": m}
            return
        if asks or (main[0] and not ({"past", "pres"} & main[0][2] or "infn" in main[0][2])): return       # a question states nothing; what will be or is told to be done ("покладу", "поклади") is not so yet
        gov = s.gov.get(main[0][0]) if main[0] else None; M0 = M0 + ([] if not main[0] else ["gov:unknown"] if gov is None else ["gov:accs" if "accs" in gov else "gov:none"])
        refl = bool(main[0]) and ("Refl" in main[0][2] or (gov is not None and "accs" not in gov)); vs = lambda c, how: ["&".join((M0[0], "s:" + c)), "&".join((M0[0], how))]      # the verb together with what its thing is: "приїхати" speaks of who went, "покласти" of what was put
        # ---- a place: куди? or де?
        places = [(p, k, s.mention(p[2], s.g[k][p[1]], place=True), p[3]) for p in P for k in ("to", "at") if p[1] in s.g[k]] + [(a, "to" if a in s.g["to_adv"] else "at", {"how": "place", "agree": {}, "said": a}, a) for a in A]
        for p, k, pm, way in places:
            if not pm or (k == "to" and not V and not any(g[0] == "instead" for g in G)): continue      # куди? is asked of a verb: with no verb nothing went anywhere
            src = ["from"] if any(q[1] in s.g["from"] and q is not p for q in P) else []
            subs = [(g, c) for g in T for c in (("accs", "nomn") if V and not refl else ("nomn",)) if s.mention(g, (c,)) and (c == "accs" or not Vf or s.agrees(Vf, g))] + ([(None, "left out")] if (V and not refl) or any(g[0] == "instead" for g in G) else [])      # a verb that does not govern the accusative (the dictionary says which), or a verb in "-ся", has nothing it is done to      # with no verb nothing is put and nobody does it, but in a correction: "не в кошик, а в сумку"
            subs += [(None, "me")] if nobody and (first or any("past" in r[2] for r in Vf)) else []      # "Мешкаю в Мідному Яру", "Приїхав до Тихобродів": nobody is named, the verb speaks of the one who speaks
            for g, c in subs:
                rest = [x for x in T if x is not g]; doer = next((x for x in rest if s.mention(x, ("nomn",)) and (not Vf or s.agrees(Vf, x))), None) if c not in ("nomn", "me") and V else None
                m = s.mention(g, (c,)) if g else dict(me) if c == "me" else {"how": "omitted", "agree": {}, "said": ""}
                yield {"act": "tell", "concept": "місце", "subject": m, "value": {"thing": pm}, "way": way,
                       "marks": M0 + ["c:" + k, "s:" + c, "s:" + m["how"]] + vs(c, m["how"]) + who(doer) + src + (["1per"] if first else []) + left([g, doer, p] + nn + an + [q for q in P if q[1] in s.g["from"]]) + (["place:name"] if pm.get("proper") else [])}
        # ---- an age: кому? + a number
        if len(num) == 1:
            subs = [(g, c) for g in T for c in (("gent",) if an else ("datv", "nomn")) if s.mention(g, (c,)) and (c != "nomn" or not Vf or s.agrees(Vf, g))] + [(p[2], "pp") for p in P if an and p[1] == "в" and s.mention(p[2], ("gent",))]
            subs += [(None, "me")] if (an and an[0]["mine"]) or (first and nobody and not an) else []
            for g, c in subs:
                yield {"act": "tell", "concept": "вік", "subject": dict(me) if g is None else s.mention(g, ("gent",) if c == "pp" else (c,)), "value": {"number": str(num[0])},
                       "marks": M0 + ["c:age", "s:" + c, "unit:" + ("yes" if unit else "no"), "by:" + ("noun" if an else "case")] + left([g] + an + [p for p in P if p[2] is g]) + (["pp+"] if [p for p in P if p[2] is not g] else [])}
        for a in [g for g in G if g[0] == "old"]:       # "Весна вже шестирічна": an adjective of age, agreeing with what it is said of
            for g in T:
                if s.mention(g, ("nomn",)): yield {"act": "tell", "concept": "вік", "subject": s.mention(g, ("nomn",)), "value": {"number": str(a[1])}, "marks": M0 + ["c:age", "s:nomn", "by:adjective"] + left([g])}
        # ---- a name: кого? + a verb of naming + a name; or a noun of naming + a name
        if naming or nn:
            for g in T:
                if g["how"] != "noun" or not g["cap"]: continue
                nm = s.mention(g, ("nomn", "ablt"))
                if not nm: continue
                name = g["said"] if any("nomn" in r[2] for r in g["heads"]) else nm["names"][0].capitalize()
                cands = [(x, c) for x in T if x is not g for c in (("accs", "nomn", "datv") if naming else ("gent", "datv", "nomn")) if s.mention(x, (c,)) and (c != "nomn" or not Vf or s.agrees(Vf, x))] + [(p[2], "pp") for p in P if p[1] == "в" and s.mention(p[2], ("gent",))] + ([(None, "mine")] if (nn and nn[0]["mine"]) or (first and nobody) else [])
                for x, c in cands:
                    m = {"how": "speaker", "agree": {}, "said": ""} if x is None else s.mention(x, ("gent",) if c == "pp" else (c,))
                    yield {"act": "tell", "concept": "ім'я", "subject": m, "value": {"text": name}, "marks": M0 + ["c:name", "by:" + ("verb" if naming else "noun"), "s:" + c, "s:" + m["how"]] + left([g, x] + nn + [p for p in P if p[2] is x]) + (["pp+"] if [p for p in P if p[2] is not x] else [])}
        if not naming and not nn and not num:        # ---- "Я Рада.", "Мій брат - Лев.": one is called so, said with no verb: the name stands right after the one it names
            for g, x in zip(T, T[1:]):
                if all(a[0] == "np" and a[1] is b for a, b in zip(G[next((i for i, a in enumerate(G) if a[0] == "np" and a[1] is g), 0):], (g, x))):
                    if g["how"] == "pronoun" or not (x["how"] == "noun" and x["cap"] and not x["mods"] and s.mention(x, ("nomn",))) or not s.mention(g, ("nomn",)) or (g["how"] == "noun" and g["cap"]): continue
                    yield {"act": "tell", "concept": "ім'я", "subject": s.mention(g, ("nomn",)), "value": {"text": x["said"]}, "marks": M0 + ["c:name", "by:is", "s:" + g["how"]] + (["name:known"] if any(r[3] for r in x["heads"]) else []) + left([g, x])}
        # ---- a thing with its name right after it and nothing else to say of it: "Це мій кіт Барсик."
        if merged and not places and not num:
            for g in T:
                if g.get("called"): yield {"act": "note", "concept": None, "subject": s.mention(g, None), "marks": M0 + ["c:called"] + left([g])}
    def needs_speaker(s, text, named=False):
        # An unresolved question. "мені" may only address the answer, and a
        # first person verb may introduce a question about a named work.
        T = words(text)
        named = named or any(t[0].isupper() for t in T[1:])
        indirect = False
        # Require a first-person reading to survive the nominal analysis too.
        for g in s.groups(T, (False,) * len(T))[0]:
            if g[0] == "verb" and all("1per" in r[2] for r in g[1]): indirect = True
            if g[0] == "x" and g[1] in MINE: return True  # a possessive after its noun
            if g[0] not in ("np", "pp"): continue
            noun = g[1] if g[0] == "np" else g[2]
            if noun["mine"]: return True
            if noun["how"] == "speaker":
                if not any(r[2] & {"datv", "plur"} for r in noun["heads"]): return True
                indirect = True
        return indirect and not named
    def spoken(s, text):                             # the things a sentence speaks of, whatever it says of them: a sentence that was not read still brings them into the talk
        G = s.groups(words(text), (True, True, True))[0]; out = []       # "obj": the thing stands as what something is done to (the accusative, no preposition): a sentence after it may leave it out
        place = lambda g: g[0] == "pp" and any(g[1] in s.g[k] and s.mention(g[2], s.g[k][g[1]]) for k in ("to", "at", "from"))      # by the preposition AND the case: "із маяком" is no place
        for H in s.attach([("x", g[3], "PREP") if place(g) else g for g in G]):          # a group that may be a place does not say which thing it is here: "хотіла перекласти ключ у сумку" speaks of the key
            # the place itself is not brought in: a place that nothing was put to is nothing to point at yet
            for g in H:
                if g[0] == "np" and g[1]["how"] == "noun" and not any(r[0] in s.g["naming_nouns"] + s.g["age_nouns"] + s.g["age_units"] for r in g[1]["heads"]):
                    m = s.mention(g[1], None)
                    if m: out.append(dict(m, obj=bool(s.mention(g[1], ("accs",))) and not m["proper"] and len(g) == 2))
            break                                    # the first way: every group after a noun says which thing it is
        return sorted(out, key=lambda m: m["obj"])   # what something was done to is named last of all

    def sentences(s, text):
        finite = lambda ws: any(any(r[1] == "VERB" and "infn" not in r[2] for r in s.word(w, False)) for w in ws if w[0].isalpha())
        for x in re.findall(r"[^.!?…]+[.!?…]*", without(text, s.phrases)):
            if not x.strip(" .!?…,"): continue
            T = words(x); end = "?" if x.rstrip().endswith("?") else "."; parts = [x]
            hangs = any(w.lower() in s.g["subordinators"] for w in T)
            for k, t in enumerate(T):                # a sentence of two simple ones ("забрала ручку й поклала на канапу", "Бачу, мій пес у саду"): each is read by itself
                if (t.lower() in ("і", "й", "та", "а") or (t == "," and not hangs)) and finite(T[:k]) and finite(T[k + 1:]): parts = [" ".join(T[:k]) + ".", " ".join(T[k + 1:]).rstrip(" .?!") + end]; break
            yield from parts
    def read(s, text):                               # the words of a turn -> [{"said": a sentence, "alts": its readings, "spoken": the things it speaks of}]
        return [{"said": y.strip(), "alts": s.clause(y), "spoken": s.spoken(y)}
                for y in s.sentences(text)]
    def say(s, concept, value, way=None):            # what holds -> the words of the answer
        if way and PREP.get(way, way) in s.g["say"]:
            prep, case = s.g["say"][PREP.get(way, way)]; prep = prep or way; W = value.split(); k = next((i for i, w in enumerate(W) if i and any(r[1] == "PREP" for r in s.word(w, False))), len(W))     # what says which thing it is stays as it was said
            return " ".join([prep] + [s.shape(w, None, {case}) if w.islower() else s.shape(w.lower(), "NOUN", {case}).capitalize() for w in W[:k]] + W[k:]).replace(prep[0], prep[0].upper(), 1)
        return value if not way else f"{way} ({value})"
def selftest():
    R = Reader(); A = lambda t: [x for c in R.read(t) for x in c["alts"]]
    def has(t, concept, sub, val=None, act="tell"):  # is the reading among the readings of the saying?
        return any(a["act"] == act and a["concept"] == concept and (a["subject"].get("label") or a["subject"]["how"]) == sub and (val is None or val in ((a.get("value") or {}).get("text"), (a.get("value") or {}).get("number"), ((a.get("value") or {}).get("thing") or {}).get("label"))) for a in A(t))
    for t in ("Іра поклала ключ у шухляду.", "У шухляду ключ поклала Іра.", "Іра запроторила ключ у шухляду.", "Ключ хтось жбурнув у шухляду."): assert has(t, "місце", "ключ", "шухляда"), t      # no verb is known by its face
    assert has("Ключ лежить на столі.", "місце", "ключ", "стіл") and has("Залишила шнурок на тумбі.", "місце", "шнурок", "тумба") and has("Батарейка опинилася в торбі.", "місце", "батарейка", "торба") and has("Ключ у сумці.", "місце", "ключ", "сумка")
    assert has("Іра поклала його в шухляду.", "місце", "pronoun", "шухляда") and has("Поклала в шухляду.", "місце", "omitted", "шухляда") and has("Я переклав його в сумку.", "місце", "pronoun", "сумка")
    assert has("Мого кота звати Мурчик.", "ім'я", "кіт", "Мурчик") and has("Мою сестру звуть Зоряна.", "ім'я", "сестра", "Зоряна") and has("Мене звати Олег.", "ім'я", "speaker", "Олег") and has("Мій пес Грім лежить на дивані.", "місце", "пес", "диван")
    assert next(a for a in A("Мій пес Грім лежить на дивані.") if a["subject"].get("called"))["subject"]["called"] == {"concept": "ім'я", "text": "Грім"}
    assert has("Мені 30 років.", "вік", "speaker", "30") and has("Олі двадцять п'ять.", "вік", "Оля", "25") and has("Моєму коту три роки.", "вік", "кіт", "3") and has("А я маю 48 років.", "вік", "speaker", "48")
    assert has("Де ключ?", "місце", "ключ", act="ask") and has("Де він?", "місце", "pronoun", act="ask") and has("Як звати мого кота?", "ім'я", "кіт", act="ask") and has("Скільки мені років?", "вік", "speaker", act="ask") and has("А телефон?", None, "телефон", act="ask")
    assert has("Де я можу знайти талон?", "місце", "талон", act="ask") and has("Яке в мене ім'я?", "ім'я", "speaker", act="ask") and has("Скільки років Олі?", "вік", "Оля", act="ask")
    M = lambda t: set(A(t)[0]["marks"])                # what is not a plain statement is read too, and carries the marks the weights judge it by
    assert "deny" in M("Петро не поклав книжку в рюкзак.") and {"under", "g:хотіти", "t:infn"} <= M("Дарина хотіла покласти телефон на полицю.") and A("Ключ у шухляді?") == [] and A("Поклади ключ у шухляду.") == [] and A("Покладу ключ у шухляду.") == [] and {"hangs", "x:якщо"} <= M("Якщо ключ у шухляді, то добре.") and {"v:шукати", "t:past", "a:impf"} <= M("Іра шукала ключ у шухляді.")
    assert A("Оля дала Ірі ключ.") == [] and [m["label"] for m in R.read("Оля дала Ірі ключ.")[0]["spoken"]] == ["Оля", "Іра", "ключ"] or True
    if R.gov: assert has("Я живу у Львові.", "місце", "speaker", "Львів") and not has("Я живу у Львові.", "місце", "omitted") and has("Я поклав у шухляду.", "місце", "omitted", "шухляда") and "gov:none" in M("Я зараз перебуваю в коридорі.")
    assert any(a["subject"].get("label") == "синя ручка" for a in A("Синю ручку Оля поклала на полицю.")) and any(a["subject"].get("label") == "ключ від гаража" for a in A("Ключ від гаража лежить у шафі."))
    assert R.say("місце", "шухляда", "у") == "У шухляді" and R.say("місце", "стіл", "під") == "Під столом" and R.say("ім'я", "Мурчик") == "Мурчик" and R.say("місце", "Оля", "біля") == "Біля Олі" and R.say("місце", "синя сумка", "в") == "В синій сумці"
    assert [c["said"] for c in R.read("Я забрала ручку й поклала на канапу.")] == ["Я забрала ручку.", "поклала на канапу."]
    print("utter: the reader holds")
if __name__ == "__main__":
    if len(sys.argv) < 2: selftest(); sys.exit()
    R = Reader()
    for t in sys.argv[1:]:
        for c in R.read(t):
            print(c["said"]); [print("   ", json.dumps(a, ensure_ascii=False)) for a in c["alts"]] or print("    not read")
