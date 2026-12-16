"""Ukrainian realisation of the text game. Invert the bindings for prompts and actions."""
from itertools import groupby

from lang.uk import utter


def sentence(text, end="."):
    return text[:1].upper() + text[1:] + end


PRONOUN = {"@self": "я", "@player": "ти"}
NUMBER = {"none": "жодного", "one": "одне", "two": "два", "three": "три"}
MESSAGES = {
    "missing": "Ще не знаю.",
    "outside": "Таку кількість я ще не вмію назвати.",
    "mismatch": "Знаю про предмет, але не знаю, про кого йдеться.",
    "empty": "У нашій грі поки нічого.",
    "closed": "Гру завершено. Повертаюся до того, що було до неї.",
    "locked": "Моє ім’я в цій грі вже визначене.",
    "blocked": "Зараз я не можу цього зробити.",
    "partial": "Щось змінилося, але я ще не знаю, що саме.",
    "rollback": "Не змогла виконати все разом. Нічого не змінила.",
    "cycle": "Виходить замкнене коло. Перевірмо, що де лежить.",
    "conflict": "Мої уроки суперечать один одному.",
    "ambiguous": "Є кілька можливих тлумачень. Скажи інакше, будь ласка.",
    "full": "У цій грі вже забагато ходів.",
    "unread": "Я ще не зрозуміла. Скажи інакше, будь ласка.",
}


BASIS = {
    "assertion": "лише твердження джерела",
    "context": "є зв’язок між статтями, який сам собою цього не доводить",
    "citation": "є посилання на документ",
    "definition": "зі словникового значення",
}


def reference(reading, proof, local=None):
    statement = ""
    if local:
        statement = f" Для гри я запам’ятала «{reading.term} — {local}»."
    if reading.status == "unverified" and not proof:
        return "Маю лише непідтверджені записи. Можу показати джерело." + statement
    if not reading.claims and not reading.alternatives:
        if reading.proposed:
            return "У мене замало даних, щоб це підтвердити чи спростувати." + statement
        if reading.status == "unread":
            if proof:
                return f"Я впізнала «{reading.term}», але не зрозуміла, що саме треба з’ясувати."
            return "Впізнала назву, але не знаю, як відповісти. Запитай інакше, будь ласка."
        return (MESSAGES["ambiguous"] if reading.status == "ambiguous"
                else "У довіднику немає достатніх даних для відповіді." + statement)
    if proof:
        lines = []
        if reading.premises:
            lines.append(" → ".join((reading.term, *(c.label for c in reading.evidence))))
        for claim in reading.evidence or reading.alternatives:
            origin = dict(claim.origin)
            place = " · ".join(x for x in (origin.get("doc", claim.id), origin.get("at")) if x)
            lines.append(f"«{claim.label}» — {origin['source']} · {BASIS[claim.basis]} · {place}")
        return "\n".join(lines) + ("\n" + statement.strip() if statement else "")
    strongest = {}
    for claim in sorted(reading.claims, key=lambda c: -c.strength):
        strongest.setdefault(claim.label, claim)
    lines = []
    for uncertain, group in groupby(strongest.values(), lambda c: c.basis == "context"):
        facts = list(group)
        names = dict.fromkeys(dict(c.origin)["source"] for c in facts)
        values = ", ".join(c.label for c in facts)
        if reading.proposed and reading.premises:
            lines.append("Так. " + " → ".join((reading.term, *(c.label for c in reading.evidence))) + ".")
        elif reading.proposed:
            caution = " Я не певна, що це правильно." if uncertain else ""
            lines.append(f"Так зазначено у {', '.join(names)} — «{values}»." + caution)
        elif uncertain:
            lines.append(f"Можливо, {values} ({', '.join(names)}). Тут я не певна.")
        else:
            lines.append(f"За даними {' і '.join(names)} — {values}.")
    return " ".join(lines) + statement


class Voice:
    def __init__(self, language, alignment, examples):
        self.uk = language
        self.reader = language.reader
        self.alignment = alignment
        self.examples = examples
        self.who = {i for i, text in enumerate(examples) if language.asks_who(text)}

    def fits(self, frame, values):
        forms = [i for i, _ in self.alignment.forms((frame[0],), frame[1:])]
        return (not forms or not self.who.issuperset(forms)
                or all(self.uk.possible_agent(self.noun(v)) for v in values))

    def noun(self, key, case="nomn"):
        if key in PRONOUN:
            return self.reader.shape(PRONOUN[key], "NPRO", {case})
        if " " in key and case != "nomn":
            words = utter.words(key)
            parsed = self.reader.noun(words, 0)
            if parsed and parsed != "other":
                group, end = parsed
                head = group["heads"][0][2]
                marks = head & (set(utter.GENDERS) | {"plur"})
                # Both adjective accusatives share one dictionary tag. The
                # head's animacy distinguishes them for masculine and plural.
                inanimate = "inan" in head and marks & {"masc", "plur"}
                modifier = "nomn" if case == "accs" and inanimate else case
                mods = [self.reader.shape(v, "ADJF", {modifier} | marks) for v, *_ in group["mods"]]
                return " ".join([*mods, self.noun(group["said"], case), *words[end:]])
        proper = any(v == key and "Name" in g
                     for v, _, g, _ in self.reader.word(key.capitalize(), False))
        word = key
        if case != "nomn":
            for reading in self.reader.m.parse(key):
                # As in Reader.word, the dictionary can omit the case of a lemma.
                if (reading.tag.POS == "NOUN" and reading.normal_form == key and reading.tag.case in (None, "nomn")
                        and "Surn" not in reading.tag and ("Name" in reading.tag) == proper):
                    form = reading.inflect({case})
                    if form:
                        word = form.word
                        break
        return word.capitalize() if proper else word

    def verb(self, key, subject):
        person = {"@self": "1per", "@player": "2per"}.get(subject, "3per")
        return self.reader.shape(key, "VERB", {"pres", "sing", person})

    def gender(self, subject):
        tokens = utter.words(self.noun(subject))
        forms = self.reader.word(tokens[-1], False)
        return next((g for _, p, tags, _ in forms if p == "NOUN"
                     for g in utter.GENDERS if g in tags), "plur")

    def adjective(self, key, subject):
        return self.reader.shape(key, "ADJF", {self.gender(subject), "nomn"})

    def express(self, event, *, ask=False, past=False, prefer=None):
        """Inflect the new roles in a demonstrated question or action."""
        kinds = ("get", "all", "root", "last") if ask else ("do",)
        forms = self.alignment.forms(kinds, event)
        choice = min(forms, key=lambda pair: (pair[0] != prefer, pair[0]), default=None)
        if choice is None:
            return "Уточни, будь ласка" if ask else "дія"
        i, pattern = choice
        tokens = iter(utter.words(self.examples[i]))
        out = []
        for slot, word in zip(pattern.slots, pattern.words):
            if word[0][1][2]:
                out.append(next(tokens).lower())
            shown = next(tokens)
            if shown in (".", "!", "?"):
                continue
            if slot is not None:
                value = event[slot - 1]
                pos, case, _ = next(tag for k, tag, _ in word if k == pattern.frame[slot])
                if pos == "NOUN":
                    shown = self.noun(value, case)
                elif pos == "VERB":
                    shown = self.verb(value, event[1])
                else:
                    shown = value
            else:
                shown = shown.lower()
                for key, (pos, mood, _), _cost in word:
                    if pos == "VERB" and mood == "impr":
                        shown = self.reader.shape(key, pos, {"past", "femn"}) if past else key
                        break
                    if pos == "VERB" and mood == "pres":
                        shown = self.verb(key, event[1])
                        break
                    if pos == "VERB" and mood == "past":
                        shown = self.reader.shape(key, pos, {"past", self.gender(event[1])})
                        break
            out.append(shown)
        return " ".join(out)

    def place(self, value, notes):
        for note in reversed(notes):
            for word in self.uk.encode(note.said, mentions=[]):
                for key, tag, _ in word:
                    # A possessor in the genitive stays a possessor when
                    # speaker and addressee switch, not a locative container.
                    if key == value and key in PRONOUN and tag[1:] == ("gent", "в"):
                        return "У " + self.noun(value, "gent")
                    if key == value and tag[2] in self.reader.g["say"] and tag[1] != "gent":
                        prep, case = self.reader.g["say"][tag[2]]
                        prefix = prep or tag[2]
                        return ("у" if prefix == "в" else prefix) + " " + self.noun(value, case)
        return "У " + self.noun(value, "gent")

    def answer(self, result, notes):
        mode, rel, x, *_ = result.frame
        value = result.values[0]
        if mode == "count":
            return NUMBER[value]
        if mode == "all":
            phrases = {n.quantity[0]: n.quantity[2] for n in notes if n.quantity}
            return ", ".join(phrases.get(v) or self.noun(v) for v in result.values)
        if mode == "last":
            if rel == "feel":
                return "Бо " + value
            return self.noun(value)
        if rel == "at":
            return self.place(value, notes) if mode == "root" else "У " + self.noun(value, "gent")
        if rel == "name":
            return self.noun(x, "accs") + " звати " + value.capitalize()
        if rel == "turn":
            return {"@player": "твоя черга", "@self": "моя черга"}.get(value, self.noun(value))
        if rel == "doing":
            return self.verb(value, x)
        if rel == "quality":
            return self.adjective(value, x)
        if rel == "want":
            return self.noun(value, "accs")
        return self.noun(value)

    def assessment(self, check, scene, explain):
        result, status = check.result, check.result.status
        if explain and result.by:
            return self.render(result._replace(status="proof"), scene)
        if status == "ask":
            prompt = sentence(self.express(result.frame[1:], ask=True, prefer=check.source.example), "?")
            if explain:
                return "Мені бракує відповіді на запитання «" + prompt + "»"
            return "Ще не знаю. Можу запитати в тебе. " + prompt
        if explain:
            return "Я спробувала це на копії нашої гри."
        if status == "ready":
            return "Так, я можу " + self.express(result.values[0]) + "."
        if status == "plans":
            return "Не одразу. Ось як можна це зробити. " + self.render(result, scene)
        if status in {"unknown", "missing"}:
            return "Мені ще бракує знань для цього завдання."
        return self.render(result, scene)

    def render(self, result, scene):
        status, values, by, frame = result[:4]
        if status in MESSAGES:
            return MESSAGES[status]
        steps = [scene.history[i] for i in by]
        notes = [note for step in steps for note in step.source or ()]
        if status == "proof":
            if not notes:
                return "Це моє ім’я на початку гри."
            quotes = (q for q, _ in groupby(n.said.rstrip(".") for n in notes))
            return "Спираюся на ці репліки — " + " → ".join("«" + q + "»" for q in quotes) + "."
        if status == "ask":
            return sentence(self.express(frame[1:], ask=True), "?")
        if status == "answer":
            return sentence(self.answer(result, notes))
        if status == "done":
            ids = [s.source[-1].example for s in steps if s.source and s.event in values]
            return " ".join(sentence(self.express(event, past=True, prefer=i))
                            for event, i in zip(values, ids[-len(values):]))
        if status == "plans":
            return sentence(" або ".join(" → ".join(self.express(e) for e in path) for path in values))
        if status == "comparison":
            a, b, sign, x, y = values
            symbol = {-1: "<", 0: "=", 1: ">"}[sign]
            return sentence(f"{self.noun(a)} ({NUMBER[x]}) {symbol} {self.noun(b)} ({NUMBER[y]})")
        if status == "groups":
            return "\n".join(sentence(k + " — " + ", ".join(map(self.noun, group)))
                             for k, group in values)
        if status == "clarify":
            if values:
                prompt = sentence("що саме, " + " чи ".join(map(self.noun, values)), "?")
                return prompt + (" Повтори дію з повною назвою." if frame[:1] == ("do",) else "")
            return "Про кого або про що йдеться?"
        if status == "noted":
            return "Запам’ятала для цієї гри."
        return "Ще не знаю."
