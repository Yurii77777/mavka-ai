"""How Mavka speaks of what a person told her earlier."""
import time

MONTHS = ("січня", "лютого", "березня", "квітня", "травня", "червня",
          "липня", "серпня", "вересня", "жовтня", "листопада", "грудня")
NOTED = {"new": "Запам’ятала.", "repeated": "Так, я це пам’ятаю.",
         "revised": "Запам’ятала по-новому. Як було раніше, теж пам’ятаю."}
ORDER = ("revised", "new", "repeated")
PARTLY = " Частину репліки я не зрозуміла."
CONFIRMED = "Добре. Тепер я певна."
DENIED = "Зрозуміла, це не так."
PEOPLE = "розмови з людьми"
YES = "Так."
SAME = "Це те саме, що й перед цим?"
LEARNED = "Добре. Запам’ятала, що так теж кажуть."
OK = "Добре."
NO = "Ні."
UNSURE = "Цього я ще не знаю."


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


def unknown(question):
    return f"Цього слова я ще не знаю. {question}"
