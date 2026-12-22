"""Ukrainian realisation of the text game. Invert the bindings for prompts and actions."""
from itertools import groupby

from episode import kind
from lang.uk import utter


def sentence(text, end="."):
    return text[:1].upper() + text[1:] + end


PRONOUN = {"@self": "я", "@player": "ти"}
REVERSE = {"@self": "@player", "@player": "@self"}
FEMININE = {2: "дві"}  # the only numeral above one that agrees in gender

MESSAGES = {
    "missing": "Ще не знаю.",
    "outside": "Таку кількість я ще не вмію назвати.",
    "mismatch": "Знаю про предмет, але не знаю, про кого йдеться.",
    "empty": "Поки нічого.",
    "closed": "Добре, повертаюся до того, що було раніше.",
    "locked": "Моє ім’я вже визначене.",
    "blocked": "Зараз я не можу цього зробити.",
    "partial": "Щось змінилося, але я ще не знаю, що саме.",
    "rollback": "Не змогла виконати все разом. Нічого не змінила.",
    "cycle": "Виходить замкнене коло. Перевірмо, що де лежить.",
    "conflict": "Мої уроки суперечать один одному.",
    "ambiguous": "Є кілька можливих тлумачень. Скажи інакше, будь ласка.",
    "full": "Ця розмова вже задовга для мене. Почнімо нову.",
    "unable": "Цього я ще не вмію.",
    "unread": "Я ще не зрозуміла. Скажи інакше, будь ласка.",
}


BASIS = {
    "assertion": "лише твердження джерела",
    "context": "підстава непряма, підтвердження бракує",
    "citation": "є посилання на документ",
    "definition": "з визначення у джерелі",
}


NO = "Ні"


def reference(reading, proof, local=None):
    statement = ""
    if local:
        statement = f" Від тебе я чула «{reading.term} — {local}»."
    if reading.status == "unverified" and not proof:
        return "Маю лише непідтверджені записи. Можу показати джерело." + statement
    if reading.counter:
        chain = " → ".join((reading.term, *(c.label for c in reading.premises)))
        distinction = (f"У цьому довіднику групи «{reading.premises[-1].label}» "
                       f"і «{reading.counter.label}» не перетинаються.")
        if not proof:
            return f"{NO}. {chain}. {distinction}" + statement
    if not reading.evidence and not reading.alternatives:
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
        if reading.counter:
            lines.extend((chain, distinction))
        elif reading.premises:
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
        if uncertain:
            lines.append(f"Можливо, {values} ({', '.join(names)}). Тут я не певна.")
        elif reading.proposed and reading.premises:
            lines.append("Так. " + " → ".join((reading.term, *(c.label for c in reading.evidence))) + ".")
        elif reading.proposed:
            lines.append(f"Так зазначено у {', '.join(names)} — «{values}».")
        else:
            lines.append(f"За даними {' і '.join(names)} — {values}.")
    return " ".join(lines) + statement


def partly(sentences):
    """Name what was not read. A count of sentences would leave the person guessing."""
    said = ", ".join("«" + s.strip().rstrip(" .!…") + "»" for s in sentences)
    return f" А цього не зрозуміла: {said}." if said else " Частину репліки я не зрозуміла."


class Voice:
    def __init__(self, language, alignment, examples, numbers):
        self.uk = language
        self.reader = language.reader
        self.alignment = alignment
        self.examples = examples
        self.numbers = numbers
        self.who = {i for i, text in enumerate(examples) if language.asks_who(text)}

    def fits(self, frame, values):
        forms = [i for i, _ in self.alignment.forms((frame[0],), frame[1:])]
        return (not forms or not self.who.issuperset(forms)
                or all(self.uk.possible_agent(self.noun(v)) for v in values))

    def counted(self, key, size):
        """So many of a thing: a part of a group is said by what it is now, not by the old words."""
        key = kind(key)
        if size == 1:
            return self.noun(key)
        few = size is None or size % 10 in (2, 3, 4) and size % 100 not in (12, 13, 14)
        noun = self.reader.shape(key, "NOUN", {"plur", "nomn" if few else "gent"})
        if size is None:
            return noun
        number = next((w for w, n in self.reader.num.items() if n == size), str(size))
        feminine = any("femn" in tags for base, pos, tags, _ in self.reader.word(key, False) if pos == "NOUN" and base == key)
        return f"{FEMININE.get(size, number) if feminine else number} {noun}"

    def noun(self, key, case="nomn"):
        key = kind(key)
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
        # A noun of two genders takes the one that more of its readings have.
        found = [g for _, p, tags, _ in forms if p == "NOUN" for g in utter.GENDERS if g in tags]
        return max(found, key=lambda g: (found.count(g), -found.index(g)), default="plur")

    def adjective(self, key, subject):
        # A form the speaker gave stays when the noun can have its gender.
        tokens = utter.words(self.noun(subject))
        possible = {g for _, p, tags, _ in self.reader.word(tokens[-1], False) if p == "NOUN"
                    for g in utter.GENDERS if g in tags}
        if any(p == "ADJF" and "nomn" in tags and possible & tags for _, p, tags, _ in self.reader.word(key, False)):
            return key
        return self.reader.shape(key, "ADJF", {self.gender(subject), "nomn"})

    def express(self, event, *, ask=False, past=False, prefer=None):
        """Inflect the new roles in a demonstrated question or action."""
        kinds = ("get", "all", "root", "last") if ask else ("do",)
        forms = self.alignment.forms(kinds, event)
        choice = min(forms, key=lambda pair: (pair[0] != prefer, pair[0]), default=None)
        if choice is None:
            return "Уточни, будь ласка" if ask else "дія"
        return self.surface(*choice, event, past)

    def surface(self, i, pattern, event, past=False):
        tokens = iter(utter.words(self.examples[i]))
        out = []
        taught = next((self.gender(word[0][0]) for slot, word in zip(pattern.slots, pattern.words)
                       if slot == 2 and type(word[0][0]) is str), None)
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
                    # A verb shown in the infinitive stays in the infinitive.
                    shown = self.verb(value, event[1]) if case else value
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
                    if pos == "NPRO" and mood == "nomn" and taught and type(event[1]) is str and event[1] != "?":
                        # A word that agreed with the thing in the lesson agrees with the new thing.
                        if any(p == pos and "nomn" in tags and taught in tags
                               for _, p, tags, _ in self.reader.word(shown, False)):
                            shown = self.reader.shape(key, pos, {self.gender(event[1]), "nomn"})
                        break
            out.append(shown)
        return " ".join(out)

    def place(self, value, notes):
        for note in reversed(notes):
            for word in self.uk.encode(note.said, mentions=[]):
                for key, tag, _ in word:
                    # A possessor in the genitive stays a possessor when
                    # speaker and addressee switch, not a locative container.
                    if key == value and tag[1:] == ("gent", "в") and (key in PRONOUN or not any(
                            k == value and t[1] in ("loct", "accs") for k, t, _ in word)):
                        return "У " + self.noun(value, "gent")
                    if key == value and tag[2] in self.reader.g["say"] and tag[1] != "gent":
                        prep, case = self.reader.g["say"][tag[2]]
                        prefix = prep or tag[2]
                        return ("у" if prefix == "в" else prefix) + " " + self.noun(value, case)
        return "У " + self.noun(value, "gent")

    def requested(self, frame, example):
        """Cases licensed by the interrogative and its governor, before looking at the answer."""
        forms = self.alignment.forms((frame[0],), frame[1:])
        pattern = next((p for i, p in forms if i == example), None)
        if pattern is None:
            return set()
        anchors = [w for s, w in zip(pattern.slots, pattern.words) if s is None]
        questions = [{(case, prep) for _, (pos, case, prep), _ in w if pos == "NPRO" and case}
                     for w in anchors]
        questions = [q for q in questions if q]
        if len(questions) != 1:
            return set()
        cases, = questions
        verbs = {k for w in anchors for k, tag, _ in w if tag[0] == "VERB"}
        allowed = self.uk.governed(verbs)
        if allowed is not None:
            if not any(s and any(k == pattern.frame[s] and t[:2] == ("NOUN", "nomn")
                                 for k, t, _ in w) for s, w in zip(pattern.slots, pattern.words)):
                allowed.add("nomn")
            cases = {(case, prep) for case, prep in cases if prep or case in allowed}
        return cases

    def short(self, frame, value, notes, example):
        """Project the missing role of an assertion or event into a short answer."""
        gap = frame.index("?")
        event = tuple(value if i == gap else v for i, v in enumerate(frame) if i)
        source = "seen" if frame[0] == "last" else "fact"
        shown = {n.example for n in notes}
        forms = sorted(self.alignment.forms((source,), event), key=lambda pair: pair[0] not in shown)
        tags = [t for _, p in forms for s, w in zip(p.slots, p.words) if s == gap
                for k, t, _ in w if k == p.frame[s]]
        if not tags:
            # When a participant is implicit in the entire expression, use
            # the demonstrated counterpart from the listener's perspective.
            opposite = tuple(REVERSE.get(v, v) for v in event)
            for i, p in self.alignment.forms((source,), opposite):
                if not any(p.slots):
                    return self.examples[i].rstrip(".!")
            # A reply to an unfilled role explains just that role. Other
            # projections of the event (e.g. the state itself) stay independent.
            if any(p.frame[gap] == "?" for _, p in self.alignment.forms((source,), frame[1:])):
                for i, p in self.alignment.forms(("fill",), (frame[1], value)):
                    if any(s and t[0] == "CLAUSE" for s, w in zip(p.slots, p.words) for _, t, _ in w):
                        return self.surface(i, p, (frame[1], value))
        pos = tags[0][0] if tags else "NOUN"
        if pos == "VERB":
            return self.verb(value, frame[2])
        if pos == "ADJF":
            return self.adjective(value, frame[2])
        cases = self.requested(frame, example)
        observed = [(c, p) for tag, c, p in tags if tag == "NOUN"]
        options = [pair for pair in observed if pair in cases]
        if not options:
            options = list(cases) if len(cases) == 1 else observed
        case, prep = options[0] if options else ("nomn", "")
        prefix = "у" if prep == "в" else prep
        return " ".join(filter(None, (prefix, self.noun(value, case))))

    def answer(self, result, notes, example=None, scene=None):
        mode = result.frame[0]
        value = result.values[0]
        if mode == "count":
            return self.numbers[value]
        if mode == "all":
            phrases = {n.quantity[0]: n.quantity[2] for n in notes if n.quantity}
            told = {n.quantity[0]: n.quantity[1] for n in notes if n.quantity}
            for v in result.values if scene else ():
                size = scene.units.get((result.frame[1], v), 1)
                if kind(v) != v or v in told and told[v] != size:
                    phrases[v] = self.counted(v, size)
            return ", ".join(phrases.get(v) or self.noun(v) for v in result.values)
        if mode == "root":
            return " і ".join(dict.fromkeys(p if i == 0 else p[:1].lower() + p[1:] for i, p in
                                           enumerate(self.place(v, notes) for v in result.values)))
        return self.short(result.frame, value, notes, example)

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

    def render(self, result, scene, example=None):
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
        if status == "unsure":
            name = self.reader.shape(values[0], "NOUN", {"plur", "ablt"})
            hard = name[0] in "сзшжчщ" and name[1:2] not in tuple("аеєиіїоуюя")
            return f"Не зрозуміла, що сталося {'зі' if hard else 'з'} {name}. Скільки їх тепер і де?"
        if status == "ask":
            return sentence(self.express(frame[1:], ask=True), "?")
        if status == "answer":
            return sentence(self.answer(result, notes, example, scene))
        if status == "done":
            ids = [s.source[-1].example for s in steps if s.source and s.event in values]
            return " ".join(sentence(self.express(event, past=True, prefer=i))
                            for event, i in zip(values, ids[-len(values):]))
        if status == "plans":
            return sentence(" або ".join(" → ".join(self.express(e) for e in path) for path in values))
        if status == "comparison":
            a, b, sign, x, y = values
            symbol = {-1: "<", 0: "=", 1: ">"}[sign]
            return sentence(f"{self.noun(a)} ({self.numbers[x]}) {symbol} {self.noun(b)} ({self.numbers[y]})")
        if status == "groups":
            return "\n".join(sentence(k + " — " + ", ".join(map(self.noun, group)))
                             for k, group in values)
        if status == "clarify":
            if values:
                prompt = sentence("що саме, " + " чи ".join(map(self.noun, values)), "?")
                return prompt + (" Повтори дію з повною назвою." if frame[:1] == ("do",) else "")
            return "Про кого або про що йдеться?"
        if status == "noted":
            return "Запам’ятала."
        return "Ще не знаю."
