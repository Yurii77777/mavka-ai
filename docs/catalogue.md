# Як Мавка переглядає два висновки після переїзду секції

Умовний склад веде реєстр розміщення речей. Друга служба провела огляд. У досліді обидві служби вважаємо незалежними. Оператор каже, що касета в секції «Рута». Обидва записи вказують на «Дуб». Далі Мавка має знайти корпус, а після перезапуску визначити вулицю.

| Предмет | Який зв’язок | Спочатку | Після переїзду |
|---|---|---|---|
| Касета/07 | секція | Дуб | Дуб |
| Дуб | корпус | Промінь | Явір |
| Промінь | вулиця | Вишнева | Вишнева |
| Явір | вулиця | Сонячна | Сонячна |

Змінюємо лише запис про корпус секції в обох джерелах. **До повторного запитання** у журналі мають з’явитися два нові висновки. Старі записи мають зберегтися з ознакою `active = 0`.

## Дослід

Потрібні зібрана бібліотека пошуку, токенізатор, мовний модуль, ваги читачів і `sqlite3`. Запускати з кореня проєкту в Bash або Zsh. Перший рядок виводу показує нову тимчасову теку. У ній залишаються всі дані прикладу, включно з журналом без шифрування.

Ми явно даємо читачеві два питальні слова, відмінкові форми трьох понять і словник імен. У нове сховище не потрапляють абзаци, питання, готові відповіді або ребра зі спільної бази. Навчання наявних ваг передувало цьому досліду.

```sh
(
set -eu
p=.venv/bin/python
d=$(mktemp -d)
echo "$d"
store="$d/store"
"$p" -I - "$d" <<'PY'
import json, sys
from pathlib import Path

base, change = [], []
def emit(what, source="catalogue", **fields):
    item = dict(id=str(len(base)), op="assert", origin=dict(source=source),
                record=dict(type=what, **fields))
    base.append(item)
    return item

names = dict(k="Касета/07", s="Дуб", b="Промінь", r="Вишнева",
             x="Рута", n="Явір", y="Сонячна")
words = dict(секція="секції", корпус="корпусу", вулиця="вулиці")
links = [("k","секція","s"), ("s","корпус","b"), ("b","вулиця","r"), ("n","вулиця","y")]

for code, title in names.items():
    emit("thing", thing=code, title=title)
    emit("names", thing=code, names={title.lower(): 12})
for word in ("який", "яка"):
    emit("form", lang="uk", surface=word, readings=[dict(use="ask", target="entity")])
for noun, genitive in words.items():
    emit("concept", concept=noun, kind="name")
    for form in (noun, genitive):
        emit("construction", lang="uk", match=[form, "*"], emit=[noun])

def reading(code):
    return dict(raw=names[code], values=[dict(said=names[code], thing=code)])

for source in ("registry", "survey"):
    emit("witness", source, witness=source, of=source, p=0.91)
    for f in words:
        emit("means", card=source, field=f, concept=f, witness=source, stage="record")
    for left, f, right in links:
        row = emit("field", source, thing=left, card=source, field=f, **reading(right))
        if left == "s":
            change.append(dict(id="move."+source, op="replace", target=row["id"],
                               origin=row["origin"], record=row["record"] | reading("n")))

for name, rows in [("base", base), ("move", change)]:
    with (Path(sys.argv[1])/name).open("x") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)
PY

update_catalogue() {
    "$p" -I kb/pour.py "$store" data/tok.json "$d/$1"
    "$p" -I kb/bonds.py "$store" "$d/$1.claims"
    "$p" -I kb/pour.py "$store" data/tok.json "$d/$1.claims"
    cp data/kb/{session.npz,choice.npz,compose.npz,talk.json} "$store/"
}
ask_catalogue() {
    "$p" -I teacher/hear.py "$store" data/tok.json --memory "$d/journal" "$@"
}
update_catalogue base
ask_catalogue 'Секція «Касета/07» — «Рута».' 'Який корпус секції «Касета/07»?' 'Чому?'
ask_catalogue 'Яка вулиця корпусу секції «Касета/07»?' 'Чому?'
update_catalogue move
ask_catalogue 'Перевір знання'
sqlite3 -readonly "$d/journal" 'select answer, active from conclusions order by id'
ask_catalogue 'Яка вулиця корпусу секції «Касета/07»?' 'Чому?'
)
```

## Що перевірити

1. Мавка запише «Рута» як пропозицію оператора. У поясненні першого переходу мають бути джерела `registry` та `survey` і значення «Дуб».
2. На питання про корпус Мавка відповість «Промінь». Інший процес має відповісти «Вишнева». За командою «Чому?» на перших двох кроках видно «зі збережених доказів».
3. Після заміни комірок `bonds.py` має відкликати два твердження й побудувати два нові. Команда «Перевір знання» повідомить про два відкликані висновки й два перебудовані.
4. Запит до SQLite показує стан перед останнім питанням. Тепер на нього має бути відповідь «Сонячна».

```text
Промінь|0
Вишнева|0
Явір|1
Сонячна|1
```

Тут усі потрібні ребра вже є в графі. Чистий журнал теж дасть змогу знайти вулицю за поточними даними. У цьому прикладі спостерігаємо повторне використання й перегляд попередніх висновків. Пошук за браком ребер та спільні помилки джерел [перевірені окремо](dialog-research.md).
