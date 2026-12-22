"""How Mavka speaks of what a person told her earlier."""
import re
import time

LETTERS = "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя'"

MONTHS = ("січня", "лютого", "березня", "квітня", "травня", "червня",
          "липня", "серпня", "вересня", "жовтня", "листопада", "грудня")
NOTED = {"new": "Запам’ятала.", "repeated": "Так, я це пам’ятаю.",
         "revised": "Запам’ятала по-новому. Як було раніше, теж пам’ятаю."}
ORDER = ("revised", "new", "repeated")
CONFIRMED = "Добре. Тепер я певна."
DENIED = "Зрозуміла, це не так."
PEOPLE = "розмови з людьми"
YES = "Так."
SAME = "Це те саме, що й перед цим?"
LEARNED = "Добре. Запам’ятала, що так теж кажуть."
OK = "Добре."
MISREAD = "Зрозуміла, це не так. Скажи інакше, будь ласка."
NO = "Ні."
UNSURE = "Цього я ще не знаю."


def respelled(text, fix):
    """The sentence with its words put right. A capital letter stays."""
    def right(match):
        meant = fix.get(re.sub("[’ʼ`]", "'", match[0].lower()))
        return match[0] if meant is None else meant[:1].upper() + meant[1:] if match[0][0].isupper() else meant
    return re.sub(r"[^\W\d_]+(?:['’ʼ`][^\W\d_]+)*", right, text)


def day(at, now):
    """A calendar day in the local time of the machine, relative to today."""
    then, today = time.localtime(at), time.localtime(now)
    if then[:3] == today[:3]:
        return "сьогодні"
    if then[:3] == time.localtime(now - 86400)[:3]:
        return "учора"
    text = f"{then.tm_mday} {MONTHS[then.tm_mon - 1]}"
    return text if then.tm_year == today.tm_year else f"{text} {then.tm_year} року"


def noted(statuses):
    return NOTED[min(statuses, key=ORDER.index)]


def source(at, now):
    return f"Це я знаю від тебе ({day(at, now)})."


def faint(answer, at, now, question):
    """A weak trace is an uncertain answer and a request to say it again."""
    body = answer[:1].lower() + answer[1:]
    return f"Здається, {body} Я чула це від тебе ({day(at, now)}), але вже не певна. {question}"


def common(voices):
    return f"Так мені казали різні люди: {voices}."


def listing(values):
    """Several values said in a row, as one short answer."""
    text = ", ".join(values)
    return text[:1].upper() + text[1:] + "."


def other(answer):
    """She knows another value of the property. It does not rule the asked one out."""
    return f"{UNSURE} Знаю інше: {answer[:1].lower() + answer[1:]}"


def disputed(question):
    return f"Про це мені казали по-різному. {question}"


def denied(question):
    return f"{DENIED} {question}"


def meant(statement):
    """Her reading of a new way of saying, in the words she knows."""
    return f"{statement.rstrip('.')}, так?"


def misspelled(choices):
    """She thinks a word was misspelled and asks. Two likely words are both named."""
    first, *others = choices
    if others:
        text = ", ".join(f"«{w}» — це " + " чи ".join(dict.fromkeys(f"«{f[w]}»" for f in choices if w in f))
                         for w in dict.fromkeys(w for f in choices for w in f))
        return text + "?"
    return ", ".join(f"«{wrong}» — це «{meant}»" for wrong, meant in first.items()) + ", так?"


def unknown(question):
    return f"Цього слова я ще не знаю. {question}"


PLAY = "Добре, це вигадка."
REAL = "Запам’ятала, що ти так кажеш. Довідник каже інше."


def contested(values):
    """Her proof says otherwise: she says so and asks which world the saying is about."""
    return f"Довідник каже інше: {', '.join(values)}. Це насправді чи ти вигадуєш?"


def inplay(value):
    return f"У нашій вигадці — {value}."


def yousaid(value):
    return f"Від тебе я чула інше: {value}."


def because(said, at, now):
    return f"{source(at, now)} Твої слова: «{said}»"


def agreed(question, answer):
    """Her proposal and the person's reply to it, as the words a trace is kept with."""
    return f"{question} — {answer}"
