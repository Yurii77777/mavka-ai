"""A small, self-contained classroom. Only the teacher and examiner count."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kb"))
from units import Learner

WORDS = ("жодного", "одне", "два", "три")
ITEMS = (("А", "червоне", "ліворуч"), ("Б", "зелене", "праворуч"),
         ("В", "жовте", "посередині"))


def menu():
    for i in (1, 2):
        for last in product(*zip(ITEMS[0], ITEMS[i])):
            if last != ITEMS[i]:
                yield ITEMS[:i] + (last,)
    yield ITEMS + ITEMS[:1]


def lesson(reply):
    """The student receives scenes and the teacher's words, never the key."""
    student = Learner(len(ITEMS[0]))
    for n in range(len(ITEMS) + 1):
        scene = ITEMS[:n]
        student = student.teach(scene, reply(scene, False))
        if not student.models:
            return student
    pool = tuple(menu())
    while request := student.ask(pool):
        scene, _ = request
        student = student.teach(scene, reply(scene, True))
    return student


def teacher(scene, column):
    return WORDS[len({row[column] for row in scene})]


def display(scene):
    return " → ".join("·".join(row) for row in scene) or "Порожньо"


def play(interactive):
    print("Скільки різних яблук побачила Мавка? Кожен запис містить мітку, колір і місце.")
    print("Мітка зберігається, освітлення й місце можуть змінитися.")
    if interactive:
        print("Називай кількість одним і тим самим словом. Порожній рядок завершує гру.")

    def reply(scene, chosen):
        print("Мавка питає" if chosen else "Показ", "·", display(scene))
        if interactive:
            word = input("Твоя відповідь › ").strip()
            if not word:
                raise EOFError
        else:
            word = teacher(scene, 0)
            print("Учитель ›", word)
        return word

    try:
        student = lesson(reply)
    except (EOFError, KeyboardInterrupt):
        print("\nГру завершено. Нічого не записано.")
        return
    if not student.models:
        print("Покази суперечать один одному в межах цієї гри. Почнімо ще раз.")
        return
    print("\nНові яблука. Відповіді за уроком одного вчителя, без незалежної перевірки.")
    a = ("К", "рум’яне", "вгорі")
    b = ("Л", "рум’яне", "вгорі")
    moved = ("К", "темне", "внизу")
    c = ("М", "темне", "внизу")
    d = ("Н", "світле", "внизу")
    doubts = {"unknown_step": "ще не знаю, що змінює така поява",
              "ambiguous_unit": "за різними ознаками виходять різні відповіді"}
    for scene in ((), (a, moved), (a, b, moved), (a, b, c, b, moved), (a, b, c, d)):
        reading = student.read(scene)
        print(display(scene), "›", reading.word if reading.word is not None else doubts[reading.reason])


def exam():
    # Canonical equality patterns. Each occurrence points to its first position.
    patterns = [p for p in product(*(range(i + 1) for i in range(5)))
                if all(p[j] == j for j in p)]
    failures = 0
    for column in range(3):
        student = lesson(lambda scene, _: teacher(scene, column))
        scores = Counter()
        for rows in product(patterns, repeat=3):
            actual = student.read(zip(*rows)).word
            size = sum(i == mark for i, mark in enumerate(rows[column]))
            if size >= len(WORDS):
                scores["поза межею мовчить" if actual is None else "зайва відповідь"] += 1
            elif actual is None:
                scores["пропуск"] += 1
            else:
                scores["правильно" if actual == WORDS[size] else "помилка"] += 1
        print(f"Ознака {column + 1}, показів {len(student.lessons)}", dict(scores))
        failures += scores["зайва відповідь"] + scores["пропуск"] + scores["помилка"]
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--teach", action="store_true", help="самому давати відповіді")
    mode.add_argument("--exam", action="store_true", help="перевірити всі сцени з п’яти появ")
    args = parser.parse_args()
    if args.exam:
        sys.exit(exam())
    play(args.teach)
