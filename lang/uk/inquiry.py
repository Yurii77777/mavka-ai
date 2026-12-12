"""Ukrainian evidence cues. Return the words of the source, never a generated citation."""
import re
from . import stem

WHY = re.compile(r"(?:чому|звідки|звідки ти (?:знаєш|це знаєш)|звідки це|"
                 r"яке джерело|(?:покажи )?джерел[оа]|як ти (?:дізналася|це з'ясувала)|поясни)[?!.]*")
MONTH = r"(?:січня|лютого|березня|квітня|травня|червня|липня|серпня|вересня|жовтня|листопада|грудня)"
DATE = rf"\b\d{{1,2}}\s+{MONTH},?\s+(\d{{3,4}})\b(?:\s+року)?"
PLACE = r"[А-ЯІЇЄҐA-Z][\w’'ʼ-]*(?:\s+(?:[А-ЯІЇЄҐA-Z][\w’'ʼ-]*|на|де|фон)){0,4}"
BIO = re.compile(DATE + rf"(?:,\s*({PLACE})(?=[,;)\s–—]))?")
DIVIDER = re.compile(r"\s+[—–]\s+")
UNSUPPORTED = re.compile(r"\b(?:зараз|нині|сьогодні|тоді|станом|колишн\w*|сучасн\w*|"
                         r"у \d{3,4}|в \d{3,4}|не|чи|чому|порівняй|між|межує|або)\b", re.I)
ROLES = {
    "композитор": r"композитора|композиторки|музику написав|музику написала",
    "режисер": r"режисера|режисерки|режисер-постановник|режисером є",
    "автор": r"письменника|письменниці|авторства|автором є|поета|поетеси",
    "художник": r"художника|художниці|живописця",
    "розробник": r"розроблена компанією|розроблений компанією",
}
INVERSE = {"попередник": "наступник", "наступник": "попередник",
           "дружина": "чоловік", "чоловік": "дружина"}


def asks_why(q):
    return bool(WHY.fullmatch(" ".join(q.casefold().replace("’", "'").split())))


def supported(q):
    return len(q) <= 500 and not UNSUPPORTED.search(q)


def quoted_title(q):
    match = re.search(r'[«"]([^»"]+)[»"]', q)
    return match[1].strip().casefold() if match else None


def mentions(title, sentence):
    # Compare a contiguous title, allowing inflection and nested quotation marks.
    key = [stem(w) for w in re.findall(r"\w+", title)]
    words = [stem(w) for w in re.findall(r"\w+", sentence)]
    return bool(key) and any(words[i:i+len(key)] == key for i in range(len(words)-len(key)+1))


def continuation(q, previous):
    match = re.fullmatch(r"(?:а )?(де|коли)[?!.]*", " ".join(q.casefold().split()))
    if match and previous in ("дата народження", "місце народження", "дата смерті", "місце смерті"):
        return ("місце " if match[1] == "де" else "дата ") + previous.split()[1]


def extracts(concept, sentence, lead):
    # A parenthesised lifespan in the subject's opening definition. Do not
    # borrow a relative's dates later in the article or reverse birth/death.
    if lead and concept in ("місце народження", "місце смерті", "дата народження", "дата смерті"):
        for group in re.finditer(r"\([^()]+\)", sentence[:600]):
            if not 0 < group.start() < 160:
                continue
            bio = group[0]
            matches = list(BIO.finditer(bio))
            if not matches:
                continue
            if len(matches) == 2 and DIVIDER.search(bio[matches[0].end():matches[1].start()]):
                birth, death = matches
                if int(birth[1]) <= int(death[1]) and int(death[1]) - int(birth[1]) <= 125:
                    hit = birth if concept.endswith("народження") else death
                    key = hit[1] if concept.startswith("дата") else hit[2]
                    if key:
                        yield key, hit[0]
            break
    if lead and concept in ROLES:
        role = re.search(r"\b(?:" + ROLES[concept] + r")\s+(" + PLACE + r")", sentence)
        if role and not re.search(r"\b(?:не|без)\s*$", sentence[:role.start()], re.I):
            yield role[1], role[0]
    # Explicit named slots in the article. Do not treat arbitrary proximity as a relation.
    slot = re.match(r"(?i:" + re.escape(concept) + r")\s*[:—–]\s*(" + PLACE + r")(?=[.,;]|$)", sentence)
    if slot:
        yield slot[1], slot[0]


def outer_concept(q, rest):
    # A construction may have absorbed the head noun that belongs to the question.
    if re.search(r"(?i)\b(?:коли|році|року)\b", rest):
        if re.search(r"(?i)\bпомер(?:ла)?\b", rest):
            return "дата смерті"
        if re.search(r"(?i)\bнародил?\w*\b", rest):
            return "дата народження"
    if re.match(r"(?i)^(?:з|у|в) як(?:ої|ій) країн[иі]\b", q.strip()):
        return "країна"
    if re.match(r"(?i)^(?:з|у|в) як(?:ої|ій) області\b", q.strip()):
        return "область"
    return None


def asks_new_relation(q):
    return bool(re.search(r"(?i)\b(?:яко(?:го|ї|му)|якій|чий|звідки|скільки|де|коли|хто|яка|яке)\b", q))


def format_step(step):
    description = f"«{step['title']}» → {step['concept']} → {step['key']}"
    if step.get("recalled"):
        description += " (зі збережених доказів)"
    if step["via"] == "passage":
        return description + f" (абзац {step['paragraph']}, «{step['quote']}»)"
    if step["via"] == "inverse":
        return description + f" (у статті «{step['key']}» є зворотний зв’язок «{step['inverse']}»)"
    if step["via"] == "neighbours":
        return description + " (схожі записи й зворотне посилання, прямого доказу немає)"
    names = {"card": "картка Вікіпедії", "wikidata": "Вікідані", "text": "текст статті",
             "lead": "вступ статті", "teacher": "урок", "experience": "відгук"}
    return description + " (" + ", ".join(names.get(w, w) for w in step["witnesses"]) + ")"


def explain(receipt):
    if not receipt:
        return "У цій розмові немає попередньої відповіді з джерелом."
    parts = [format_step(s) for s in receipt.get("steps", ())]
    if receipt.get("source"):
        parts.append(f"Джерело — «{receipt['source']}». " + receipt.get("quote", ""))
    if receipt.get("status") == "budget":
        parts.append("Вичерпала час або ліміт перевірок.")
    elif receipt.get("status") == "unavailable":
        parts.append("Не вдалося прочитати джерело.")
    elif receipt.get("status") == "denied":
        parts.append("У базі є явне заперечення цього зв’язку.")
    elif receipt.get("status") == "conflict":
        parts.append("Знайшла несумісні свідчення.")
    elif receipt.get("status") == "unlinked":
        parts.append("Не можу однозначно пов’язати назву зі статтею.")
    if receipt.get("gap"):
        gap = receipt["gap"]
        parts.append(f"Не вдалося перевірити «{gap['concept']}» для «{gap['title']}».")
        if gap.get("related"):
            other = gap["related"]
            parts.append(f"У статті є інший факт — {other['concept']} → {other['key']}.")
    return "\n  ".join(parts) or "Не знайшла достатніх доказів."


def render(r):
    receipt = r["research"]
    if not r["key"]:
        return "Не знаю. " + explain(receipt)
    if receipt["status"] == "hypothesis":
        return f"Моя гіпотеза — {r['key']}. " + explain(receipt)
    steps = receipt["steps"]
    if len(steps) == 1:
        return f"{r['key']} (не певна). " + format_step(steps[0])
    chain = " → ".join([steps[0]["title"]] + [s["key"] for s in steps])
    return f"{r['key']} (не певна). {chain}."


# Only unqualified public statements with a single subject and value enter the
# journal. Never reinterpret an arbitrary personal utterance as public knowledge.
DOMAINS = {
    "географія": ("столиця", "країна", "область", "континент", "материк", "валюта"),
    "біографія": ("місце народження", "місце смерті", "дата народження",
                  "дата смерті", "батько", "мати", "чоловік", "дружина"),
    "культура": ("автор", "композитор", "режисер", "художник"),
    "історія": ("рік заснування", "перша згадка"),
    "технології": ("розробник", "виробник"),
}
DOMAIN = {f: topic for topic, fields in DOMAINS.items() for f in fields}
YEAR_FIELDS = {"дата народження", "дата смерті", "рік заснування", "перша згадка"}
RELATION = "|".join(map(re.escape, DOMAIN))
ENTITY = r"(?:[А-ЯІЇЄҐA-Z][\w’'ʼ-]*(?: +(?:[А-ЯІЇЄҐA-Z][\w’'ʼ-]*|де|фон|на)){0,6}|«[^«»?!\n]{1,100}»)"
SEPARATOR = r"(?:\s+[—–-]\s+(?:це\s+)?|\s+це\s+|\s*:\s*)"
ASSERTION = re.compile(rf"(?i:({RELATION})) +({ENTITY}){SEPARATOR}({ENTITY}|\d{{3,4}})")
REVERSE = re.compile(rf"({ENTITY}){SEPARATOR}(?i:({RELATION})) +({ENTITY})")
YEAR = re.compile(rf"({ENTITY}) (народився|народилася|помер|померла) [ув] (\d{{3,4}})(?: році)?")
RETRACT = re.compile(r"відкликаю твердження №?([1-9]\d{0,17})[.!]?", re.I)
CITATION = re.compile(r"(?:моє )?джерело\s*(?:[—–:-]|це)\s*(\S.{0,398})", re.I)


def assertion(text):
    if len(text) > 500 or "?" in text or "\n" in text:
        return None
    body, sep, basis = text.strip().rstrip(".").partition(" (джерело — ")
    if sep and (not basis.endswith(")") or not basis[:-1].strip()):
        return None
    match = ASSERTION.fullmatch(body)
    if match:
        f, name, value = match.groups()
    elif match := REVERSE.fullmatch(body):
        value, f, name = match.groups()
    elif match := YEAR.fullmatch(body):
        name, verb, value = match.groups()
        f = "дата народження" if verb.startswith("народ") else "дата смерті"
    else:
        return None
    f = f.casefold()
    if (f in YEAR_FIELDS) != value.isdigit():
        return None
    return dict(subject=name.strip("«»"), concept=f, value=value.strip("«»"),
                domain=DOMAIN[f], basis=basis[:-1].strip() if sep else None)


def review_words(result):
    if "withdrawn" in result:
        return "Твердження відкликано." if result["withdrawn"] else "Не знайшла такого активного твердження."
    if "checked" in result:
        return (f"Перевірено зв’язків — {result['checked']}. Відкликано висновків — {result['invalidated']}. "
                f"Побудовано заново — {result['rebuilt']}.")
    note = result["assessment"]
    if note["status"] == "ambiguous":
        return f"Уточни повну назву предмета твердження №{note['id']}."
    receipt = result["research"]
    state = note["verdict"]
    if state == "accepted":
        msg = "Знайшла підтвердження."
    elif state in ("rejected", "disputed", "challenged"):
        msg = f"Твій варіант — «{note['proposed']}». У джерелах бачу «{result['key']}»."
    else:
        msg = "Поки бракує незалежних свідчень."
    msg += " " + explain(receipt).rstrip(".") + "."
    if result.get("citation"):
        return msg + " Занотувала посилання. Для підтвердження потрібна перевірка самого джерела."
    if state == "challenged":
        msg += " Твої попередні відповіді в цій темі підтверджувалися. Маєш ще одне незалежне джерело?"
    elif state != "accepted":
        msg += " На чому ґрунтується це твердження?"
    return msg + f" (твердження №{note['id']})"
