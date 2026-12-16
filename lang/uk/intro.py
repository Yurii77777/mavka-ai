"""Ukrainian readings for the self-description lessons. Share the conversation dictionary."""
from typing import NamedTuple

from .. import QUOTED
from . import utter


class Reading(NamedTuple):
    features: tuple
    content: frozenset
    roles: frozenset
    arguments: frozenset


class Words:
    def __init__(self, reader, portrait, openings=()):
        self.reader = reader
        self.roles = {portrait.one("author.name").casefold(): "@maker",
                      portrait.one("name").casefold(): "@self", portrait.one("latin").casefold(): "@self",
                      "ти": "@self", "твій": "@self", "ви": "@self", "ваш": "@self",
                      "я": "@player", "мій": "@player"}
        self.address = {x.casefold() for x in portrait.read("address").items}
        self.openings = {tuple(utter.words(t.casefold().rstrip(" .!?…"))) for t in openings}
        self.longest = max(map(len, self.openings), default=0)

    def __call__(self, text):
        tokens = utter.words(utter.without(text, self.reader.phrases).rstrip(" .!?…"))
        for i, token in enumerate(tokens[:self.longest + 1]):
            if token in (",", "!", ".") and tuple(t.casefold() for t in tokens[:i]) in self.openings:
                rest = tokens[i+1:]
                if any(t.casefold() not in self.address for t in rest):
                    tokens = rest
                break
        sequence, content, syntax, roles, arguments = [], set(), [], set(), set()
        for i, token in enumerate(tokens):
            if token in (",", "—", "-", "–"):
                continue
            raw = token.casefold()
            if raw in self.address and len(tokens) > 1:
                continue
            forms = self.reader.word(token, i == 0)
            key, pos, tags, proper = forms[0] if forms else (raw, "?", (), False)
            role = self.roles.get(raw) or self.roles.get(key)
            if role:
                key = role
            elif proper or (i and token.istitle() and pos == "NOUN" and "nomn" in tags):
                key = "@person"
            elif pos == "PREP":
                key = utter.PREP.get(key, key)
            if key.startswith("@") and not (key == "@player" and "datv" in tags):
                roles.add(key)
            if pos == "VERB":
                if all("1per" in g for _, _, g, _ in forms):
                    roles.add("@player")
                if all("2per" in g or "impr" in g for _, _, g, _ in forms):
                    roles.add("@self")
            if str(pos) in ("NOUN", "NUMR", "?") or raw == "не":
                arguments.add(key)
            if raw == "не" or pos not in ("PREP", "PRCL", "CONJ", "ADVB") or any(p == "NPRO" for _, p, _, _ in forms):
                content.add(key)
            sequence.append(key)
            if role and pos == "NPRO":
                syntax.append((role, tuple(c for c in utter.CASES if c in tags)))
            for mark in ("plur", "2per", "1per", "impr"):
                if mark in tags:
                    syntax.append((mark, key))
        edges = zip([None] + sequence, sequence + [None])
        pieces = (("tri", w[i:i+3]) for w in sequence if w in content and not w.startswith("@")
                  for i in range(len(w) - 2))
        return Reading((*sequence, *edges, *syntax, *pieces), frozenset(content or sequence),
                       frozenset(roles), frozenset(arguments))


# Other topics project a full clause directly. Braced names are paths from
# the speaker in the graph. A leading $ denotes a runtime observation.
AUTHOR = "Мій {author.role} — {author.name}."
STORE = "У моїй базі є відомості про {subjects}. Мої джерела — {source}."
PHRASES = {
    "welcome": "Привіт! Я {name}. {$offer} {meeting}",
    "name": "Мене звати {name}. Латинкою — {latin}.",
    "latin": "Латинкою моє ім’я пишеться {latin}.",
    "nature": "Я {name}, {nature}. Я вчуся {purpose}.",
    "purpose": "Моя мета — {purpose}. {$skills}",
    "audience": "Мене створили для {audience}.",
    "offer": "{$offer}",
    "whyname": "Так мене назвав {author.name}, мій {author.role}. Ім’я походить з {roots}. {symbol} {life}",
    "roots": "Моє ім’я походить з {roots}. Про зв’язок із конкретним твором не знаю.",
    "address": "Можеш звертатись до мене «{address}». Мене звати {name}.",
    "rename": "Мене звати {name}. {fixed}",
    "inquiry": "Мій автор досліджує таке питання. {inquiry}",
    "author": AUTHOR + " Місце розробки — {country}. Його Telegram — {author.telegram}.",
    "maker": "{author.name} — мій {author.role}. Він також {author.bond}.",
    "tools": AUTHOR + " {tool} {support}.",
    "contact": "{author.name} у Telegram — {author.telegram}.",
    "identify": AUTHOR + " {recognition}",
    "country": "Країна, де мене створили, — {country}.",
    "child": "Мій автор називає мене дитям. {child}",
    "understand": "Що для мене значить зрозуміти людину? {understand}",
    "alive": "{life} Я вчуся {purpose}.",
    "age": "{$age} Мене створили {$birthday}.",
    "created": "Мене створили {$birthday}.",
    "level": "Мій автор {author.name} порівнює мої знання зі знаннями дитини, якій {level}. {child}",
    "subjects": STORE,
    "capabilities": "{$skills}",
    "source": "Серед моїх джерел — {source}.",
    "teach": "Можеш навести приклад. {$memory}",
    "technology": "Я поєдную {technology}. Працюю на {processor}.",
    "parameters": "{$parameters}",
    "size": "{$size}",
    "help": "Напиши моєму автору в Telegram — {author.telegram}. {help}",
    "trait": "Мені важливі {trait}.",
    "language": "Моя основна мова — {language}. Нею я поки найкраще спілкуюся.",
    "remember": "{remember} {$memory}",
    "vision": "{author.name} мріє, {vision}. Це наша мета.",
    "message": "{author.name} просив передати ось що. «{author.message}»",
}
PLAY = {
    "subjects": "{$skills} Спільна база тут не підключена.",
    "source": "У грі я спираюся на навчальні приклади й те, що ти розповідаєш. {play_memory}",
}


def joined(values, joiner="і"):
    if len(values) == 1:
        return values[0]
    return ", ".join(values[:-1]) + " " + joiner + " " + values[-1]


def skill_name(reader, skill):
    numeral = next((w for w, n in reader.num.items() if n == skill.limit), str(skill.limit))
    return skill.say.format(limit=reader.shape(numeral, "NUMR", {"gent"}))


def skills(reader, measured):
    names = [skill_name(reader, s) for s in measured if s.limit]
    if not names:
        return "Поки не можу підтвердити свої вміння в грі."
    return "У словесній грі я вмію " + joined(names, "і") + "."


def assessment(reader, skill, target, explain):
    if not skill or not skill.limit:
        return ("У мене немає успішної перевірки такого вміння." if explain
                else "Мені ще бракує знань для цього завдання.")
    if explain:
        correct = dict.fromkeys("«" + c.observed + "»" for c in skill.checks if c.level <= skill.limit)
        reason = "У пробних завданнях я правильно відповіла " + joined(list(correct)) + "."
        if any(c.level == skill.limit + 1 and c.observed != c.expected for c in skill.checks):
            reason += " З наступним завданням я ще не впоралася."
        return reason
    statement = "Я вмію " + skill_name(reader, skill) + "."
    if target is None:
        return statement
    if target <= skill.limit:
        return "Так. " + statement
    tested = any(c.level == target and c.observed != c.expected for c in skill.checks)
    return ("Поки не виходить. " if tested else "Цього ще не можу підтвердити. ") + statement


def cardinal(n, *forms):
    form = 2
    if n % 100 not in range(11, 15):
        if n % 10 == 1:
            form = 0
        elif n % 10 in (2, 3, 4):
            form = 1
    return f"{n:,} {forms[form]}".replace(",", " ")


def birthday(reader, start):
    month = next(m for m, i in reader.g["months"].items() if i == start.month)
    return f"{start.day} {month} {start.year} року"


def age(span):
    if span is None:
        return "За поточною датою я ще не можу визначити свій вік."
    units = (("рік", "роки", "років"), ("місяць", "місяці", "місяців"), ("день", "дні", "днів"))
    parts = [cardinal(n, *forms) for n, forms in zip(span, units, strict=True) if n]
    return "Мені " + joined(parts) + "." if parts else "Сьогодні мій перший день."


def parameters(values):
    number = lambda n: f"{n:,}".replace(",", " ")
    pieces = [f"розпізнавання запитань про мене — {number(values['topics'])}"]
    if "grammar" in values:
        pieces.append(f"граматичний розбір гри — {number(values['grammar'])}")
    if "talk" in values:
        pieces.append(f"розбір реплік у контексті — {number(values['talk'])}")
    total = cardinal(sum(values.values()), "навчений параметр", "навчені параметри", "навчених параметрів")
    return (f"У цих мовних компонентах разом {total}. " + joined(pieces).capitalize()
            + ". Загальної кількості параметрів усієї системи я не знаю.")


def size(counts):
    if counts is None:
        return "У грі спільну базу знань не підключено. Її розмір можна перевірити у звичайній розмові."
    objects, edges, facts = counts
    line = "У базі " + cardinal(objects, "об’єкт", "об’єкти", "об’єктів")
    if edges is None:
        return line + ". Граф зв’язків недоступний."
    return (line + " і " + cardinal(edges, "зв’язок", "зв’язки", "зв’язків") + ". Як факти позначено "
            + cardinal(facts, "зв’язок", "зв’язки", "зв’язків") + ". У цих оцінках можливі помилки.")


MEMORY = {
    "session": "Можу записати твої слова й перевірити їх. У цій сесії журнал тимчасовий.",
    "chat": "Можу використати сказане в нашій теперішній розмові.",
    "journal": "Розпізнані твердження можу записувати як твої слова в локальний журнал і перевіряти їх. Це не змінює спільну базу знань.",
}
EXPLAIN = {
    "age": "Я порахувала час від дати створення за календарем у Києві. Початок — перший запис в історії коду.",
    "created": "За дату створення взято день першого запису в історії мого коду.",
    "size": "Я порахувала об’єкти, зв’язки й позначки фактів у підключених таблицях.",
    "parameters": "Я порахувала ваги завантажених мовних компонентів. Записи про світ до них не входять.",
    "offer": "Я пропоную те, що вдалося виконати у пробній розмові.",
    "capabilities": "Я перевірила свої вміння на завданнях в окремих розмовах.",
    "remember": "Це залежить від того, яку пам’ять підключено у цій розмові.",
}


FALLBACK = "Можеш запитати, чому мене так звати."
CLARIFY = "Поки не маю певної відповіді про себе чи свого автора. Уточни, будь ласка, що саме тебе цікавить."


def personal(text, reading, reader, terms):
    """A public title or an additional subject can disambiguate a namesake."""
    participants = reading.content & {"@self", "@maker"}
    if not participants or "@person" in reading.roles or QUOTED.search(text):
        return False
    tokens = utter.words(text)
    groups, _ = reader.groups(tokens, (True, True, True))
    # The first variant attaches agreed names to their heads. A named
    # work and a question about the speaker's name have different heads.
    attached, _ = next(reader.variants(groups))
    for group in attached:
        if group[0] == "np" and "called" in group[1]:
            return any(w in reader.g["naming_nouns"] for w, *_ in group[1]["heads"])
    other = reading.arguments - terms
    if other:
        # The first dictionary reading alone is not evidence of another subject.
        for i, token in enumerate(tokens):
            variants = reader.word(token, i == 0)
            if variants and any(key in terms for key, *_ in variants):
                other = other - {variants[0][0]}
    return not other


def reply(topic, previous, mode, read, observation):
    from string import Formatter
    if topic == "evidence":
        if previous == "size" and mode == "game":
            return "У цій грі маю доступ лише до уроків і нашої розмови. Спільну базу сюди не підключено."
        if previous in ("age", "created"):
            read("created")
        if previous == "capabilities":
            observation("skills")
        return EXPLAIN.get(previous) or f"Про це розповів мій автор {read('author.name')[0]}."
    template = PHRASES.get(topic, "{" + topic + "}")
    if mode == "game":
        template = PLAY.get(topic, template)
    line = []
    for literal, key, _, _ in Formatter().parse(template):
        line.append(literal)
        if key is not None:
            if key.startswith("$"):
                line.append(observation(key[1:]))
            elif key == "address":
                line.append("» або «".join(read(key)))
            elif key == "level":
                line.append(cardinal(int(read(key)[0]), "рік", "роки", "років"))
            else:
                line.append(joined(read(key), "та" if key == "tool" else "і"))
    return "".join(line)


def complete_name(reader, text):
    """Complete just a personal name offered in reply to our opening prompt."""
    parts = utter.words(text.rstrip(".! "))
    if len(parts) == 1 and any("Name" in tags for _, _, tags, _ in reader.word(parts[0], True)):
        return f"Мене звати {parts[0]}."
    return text


def named(talk, answer):
    if talk.focus != "own:me":
        return False
    if answer.get("told") and talk.own.log:
        event = talk.own.event(talk.own.log[-1])["record"]
        return event.get("concept") == "ім'я"
    return bool(answer.get("key") and talk.last == "ім'я")
