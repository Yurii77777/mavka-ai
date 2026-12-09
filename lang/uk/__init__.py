# lang/uk - Ukrainian, as the core asks of it (lang/__init__.py).
#
# Said plainly: this is the LEGACY pack. It holds, moved here unchanged from the core (kb/common.py, kb/kb.py,
# kb/mark.py), what the store of today was built with and the models were fitted on:
#   - a crude stemmer (a list of endings, six letters), not a dictionary: every index of the store holds its keys;
#   - a list of the words of a question that name nothing (STOP). It is a list of retrieval, not of grammar: it has
#     "автор" in it beside the prepositions;
#   - the kinds of a question and the sentence of an answer by patterns of words.
# None of it is school grammar, and none of it is to be taken for it. It stays until the store is built again with
# keys of the dictionary (docs/lang.md, the order of the work). The grammar proper is beside it: grammar.jsonl (the
# questions of the cases and other constants), and government.json (what a verb governs, from the dictionary VESUM).
import re
STEMS = "uk-legacy-1"                                # the way of the keys: a store built with it is read with it
MARK = "це"
# ---- the key of a word: drop the reflexive ending, drop one inflection ending, keep at most 6 letters
SUF = sorted("ями ами ові еві єві ого ому ими іми ої ою ею єю ій ий их іх ім им ах ях ів їв ев ов ям ам ом ем єм ую юю ая яя еє ла ло ли ти ть в а у і и о е я ю ь й є ї".split(), key=len, reverse=True)
def stem(w):
    x = w.lower().replace("'", "").replace("’", "").replace("ʼ", "").replace("_", "")
    if x and "а" <= x[-1] <= "ї" or x[-1:] in "ґє":
        if len(x) > 5 and (x.endswith("ся") or x.endswith("сь")): x = x[:-2]
        for s in SUF:
            if x.endswith(s) and len(x) - len(s) >= 3: x = x[:-len(s)]; break
        x = x[:6]
    else: x = x[:10]
    return x
# ---- a question
STOP = "коли хто що який яка яке які якій якому якого яку де куди звідки скільки чому як чи це є був була було були у в на і та й з із зі до від для за про по під над при не а але або році року рік роки час назва назву називається автор автором авторка"
def ask_kind(q):
    ql = q.lower()
    if re.search(r"\bколи\b|як(ому|ого) ро", ql): return "year"
    if re.search(r"\bскільки\b|^\s*як\w+ (висот|температур|швидкіст|довжин|площ)", ql): return "num"
    if re.search(r"^\s*де\b", ql): return "place"
    if re.search(r"^\s*хто\b|\bяке місто\b", ql): return "name"
    return None
def ask_class(q):                                    # "Яка найдовша річка ..." asks for a river: the noun after the question word
    m = re.match(r"(?i)^\s*як(?:а|ий|е|і)\s+(?:най\w+\s+)?(\w+)", q)
    return m.group(1) if m and not re.search(r"(ий|ій|ша|ще|ші|на|не|ні|ва|ве)$", m.group(1)) else None
# ---- the form a word is said in: a title begins with its head word in the nominative
def first_form(forms, tw):                           # forms: {a form that was read: how often}; tw: {the first word of a title with the same key: in how many titles}
    low = {w.lower(): (c, w) for w, c in tw.items()}
    seen = [(low[f.lower()][0], forms[f], f) for f in forms if f.lower() in low]
    if seen and len(forms) > 1: return max(seen)[2]     # a card gives one form only, often not the nominative: then the titles decide
    if tw and max(tw.values()) >= 3:
        top = max(tw.values()); w = min((x for x in tw if tw[x] * 4 >= top), key=lambda x: (len(x), -tw[x]))    # of the common ones, the shortest: the nominative
        return w if next(iter(forms))[0].isupper() else w.lower()
    return max(forms, key=lambda f: (forms[f], -len(f)))
# ---- an answer as a sentence
def say(q, kind, k):
    t = q.strip().rstrip("?").strip(); cap = lambda x: x[:1].upper() + x[1:]
    m = re.match(r"(?i)^(?:коли|[ув] якому році|якого року)\s+(.+)$", t)
    if m and kind == "year": return f"{cap(m.group(1))} у {k} році."
    m = re.match(r"(?i)^хто\s+(.+)$", t)
    if m:
        rest = m.group(1); verb = re.match(r"(?i)^(є|був|була|\w+(?:в|ла|ло|ли|вся|лася|лись|ує|ає|ить))\b", rest)
        return f"{k} {rest}." if verb else f"{cap(rest)} — {k}."
    m = re.match(r"(?i)^де\s+(.+)$", t)
    if m and kind == "place": return f"{k} — там {m.group(1)}."
    m = re.match(r"(?i)^скільки\s+(.+)$", t)
    if m and kind == "num": return f"{cap(m.group(1))} — {k}."
    m = re.match(r"(?i)^як(?:а|ий|е|і)\s+(\w+)\s+є\s+(.+)$", t)
    if m: return f"{cap(k)} є {m.group(2)}."
    m = re.match(r"(?i)^як(?:а|ий|е|і)\s+(.+)$", t)
    if m:
        rest = m.group(1).split()
        if len(rest) == 2 and re.search(r"(ий|ій|ша|ще|ші)$", rest[1]): rest = rest[::-1]      # "океан найбільший" -> "найбільший океан"
        return f"{cap(' '.join(rest))} — {k}."
    return None
# ---- the measure of answers: the spellings it does not tell apart, the words of size after a number
def fold(t): return re.sub(r"[’'ʼ`]", "", t.lower().replace("ґ", "г"))
SIZES = {"тис": 1e3, "тисяч": 1e3, "тисячі": 1e3, "млн": 1e6, "мільйон": 1e6, "мільйона": 1e6, "мільйонів": 1e6, "млрд": 1e9, "мільярд": 1e9, "мільярда": 1e9, "мільярдів": 1e9}
SIZE = ("тис", "млн", "млрд")
# ---- the words a tool of the core prints for a person
T = {"nothing": "нічого не знайдено", "unsure": "(не впевнена)", "article": "стаття", "votes": "голосів від статей", "sure": "впевненість", "others": "інші варіанти", "ms": "мс", "unseen": "(не бачене)",
     "unknown": "Не знаю.", "guess": "Не впевнена. Схоже, що так:", "quote": "(цитата з енциклопедії)", "confirmed": "(факт підтверджено, спроба %d)", "none found": "(читач нічого не знайшов)",
     "do not know": "(не знаю)", "do not know: %s": "(не знаю: %s)", "ask back": "(перепитую: не розумію, про що мова)", "then is %s": "(«тоді» — це %s; що було в тому році, сховище не знає)"}
ASK = {"graph": "Де народився Тарас Шевченко?", "reader": "Чому небо блакитне?", "talk": ("Хто написав «Кобзар»?", "А де він помер?", "А скільки там людей живе?"), "nested": "Яка столиця країни, де народився Шопен?"}      # questions a tool of the core asks to warm the model up: one for the graph, one for the reader, a talk, a nested one
