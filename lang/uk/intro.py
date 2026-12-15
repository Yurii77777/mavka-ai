"""Ukrainian readings for the self-description lessons. Share the conversation dictionary."""
from typing import NamedTuple

from . import utter


class Reading(NamedTuple):
    features: tuple
    content: frozenset
    roles: frozenset
    arguments: frozenset


class Words:
    def __init__(self, reader, portrait):
        self.reader = reader
        self.roles = {portrait.one("author.name").casefold(): "@maker",
                      portrait.one("name").casefold(): "@self", portrait.one("latin").casefold(): "@self",
                      "ти": "@self", "твій": "@self", "ви": "@self", "ваш": "@self",
                      "я": "@player", "мій": "@player"}
        self.address = {x.casefold() for x in portrait.read("address").items}

    def __call__(self, text):
        tokens = utter.words(utter.without(text, self.reader.phrases).rstrip(" .!?…"))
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
    "purpose": "Моя мета — {purpose}. Уже можу {utility}.",
    "audience": "Мене створили для {audience}.",
    "offer": "{$offer}",
    "whyname": "Так мене назвав {author.name}, мій {author.role}. Ім’я походить з {roots}. {symbol}",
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
    "level": "Мій автор {author.name} порівнює мої знання зі знаннями дитини у віці {level} років. {child}",
    "subjects": STORE,
    "capabilities": "Я можу {utility}. " + STORE,
    "source": "Серед моїх джерел — {source}.",
    "teach": "Можеш навести приклад. {$memory}",
    "technology": "Я поєдную {technology}. Працюю на {processor}.",
    "parameters": "{$parameters}",
    "size": "{$size}",
    "help": "Напиши моєму автору в Telegram — {author.telegram}. {help}",
    "trait": "Мені важливі {trait}.",
    "language": "Моя основна мова — {language}. Нею я поки найкраще спілкуюся.",
    "remember": "{remember} {$memory}",
    "vision": "{author.name} мріє, {vision} Це наша мета.",
    "message": "{author.name} просив передати ось що. «{author.message}»",
}
PLAY = {
    "subjects": "У грі я вмію {game}. Спільна база тут не підключена.",
    "capabilities": "У цій грі можу {game}.",
    "source": "У грі я спираюся на навчальні приклади й те, що ти розповідаєш. {play_memory}",
    "purpose": "Я вчуся {purpose}. У грі можу {game}.",
}


def joined(values, joiner="і"):
    if len(values) == 1:
        return values[0]
    return ", ".join(values[:-1]) + " " + joiner + " " + values[-1]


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
    "game": "{play_memory}",
    "chat": "Можу використати сказане в нашій теперішній розмові.",
    "journal": "Розпізнані твердження можу записувати як твої слова в локальний журнал і перевіряти їх. Це не змінює спільну базу знань.",
}
EXPLAIN = {
    "age": "Я порахувала час від дати створення за календарем у Києві. Початок — перший запис в історії коду.",
    "created": "За дату створення взято день першого запису в історії мого коду.",
    "size": "Я порахувала об’єкти, зв’язки й позначки фактів у підключених таблицях.",
    "parameters": "Я порахувала ваги завантажених мовних компонентів. Записи про світ до них не входять.",
    "offer": "Я пропоную те, що вдалося виконати у пробній розмові.",
    "remember": "Це залежить від того, яку пам’ять підключено у цій розмові.",
}


FALLBACK = "Можеш запитати, чому мене так звати."


def reply(topic, previous, mode, read, observation):
    from string import Formatter
    if topic == "evidence":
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
