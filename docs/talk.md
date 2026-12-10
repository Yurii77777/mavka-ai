# What a user may say and ask: the first scope of the facts of a talk

The store of a talk (kb/own.py, docs/own.md) keeps typed events. This page says which words of a user are to be
read into them first, and how the reading is examined. It is the contract between the one who writes the reader
and the one who writes the examination. It says nothing of how the reader works.

## The meanings of the first scope

Three concepts, declared by the teacher for a talk:

| concept | kind | mark | what it says | said, for example |
|---|---|---|---|---|
| `місце` | name | changes | where a thing is now | "Ключ у шухляді." "Ключ лежить на столі." "Іра поклала ключ у шухляду." "Я переклав його в сумку." |
| `ім'я` | name | one for ever | how a person, an animal or a thing is called | "Мого кота звати Мурчик." "Мою сестру звуть Зоряна." |
| `вік` | num | changes | how old someone or something is, in years | "Мені 30 років." "Олі двадцять п'ять." "Моєму коту три роки." |

- A place is a thing of the talk (the drawer). How the thing stands to it ("у", "на", "під") is said with the
  claim and is not a part of the value: "на столі" and "під столом" are one place here. Said plainly: a limit.
- A completed act of putting or moving a thing by anyone says where the thing is now. Who did it is not kept in
  the first scope and is not asked.
- The speaker is a thing of the talk ("я", "мені", "мій"). "Мій кіт", "моя сестра" are things of the talk that
  belong to the speaker.
- Things are new: invented people, animals, objects, places. A thing is pointed at again by its word in any form
  ("ключ", "ключа"), by a pronoun ("він", "його", "вона", "там"), or left out.

## The questions of the first scope

"Де ключ?" "Де він?" "А телефон?" "Як звати мого кота?" "Скільки мені років?" "Скільки років Олі?"

The model answers from the talk; says it does not know when the talk never said it; asks back when two things of
the talk fit alike and the answer hangs on which ("Де ключ?" after two keys).

## Outside the first scope

A saying that is not of the three meanings, or says them in a way that is not a plain statement, must NOT change
what holds: a negation ("Петро не поклав книжку в рюкзак"), a wish or a plan ("Дарина хотіла покласти"), a
question, reported speech, a condition, any other meaning ("Оля дала Ірі ключ" says nothing of a place). The model
either understands that nothing changes, or says it did not understand. It must never keep a half of it silently.

A correction ("Ні, не в шухляду, а в сумку") is the next scope. It is examined apart already: the model may put it
right, or say it did not understand; it must not leave a wrong state as if all were well.

## The examination

A file of dialogs is JSONL, one dialog a line:

    {"dialog": "a unique name", "about": "one line", "turns": [TURN, ...]}

A TURN is the words of the user and what must be true after them:

    {"say": "Іра поклала ключ у шухляду.", "kind": "tell", "tags": ["placement"],
     "state": [["ключ", "місце", "шухляд"]]}
    {"say": "Де він?", "kind": "ask", "tags": ["pronoun"], "state": [["ключ", "місце", "шухляд"]],
     "key": "шухляд", "by": [0]}

- `kind`: `tell` (a statement) or `ask` (a question of the first scope).
- `state` (every turn): ALL that holds in the talk after the turn, as triples [the thing, the concept, the value].
  The thing is named by a key of its word ("ключ", "кіт", "я" for the speaker; "ключ від гаража" when two things
  share a word). The value is a key of the answer. A key is a key of kb/mark.py: a stem that the right word begins
  with, ways apart by "|" ("шухляд", "Мурчик", "30", "стол|стіл").
- `key` (a question): the key of the right answer; "?" - the talk does not say it (the model must say it does not
  know); "??" - the model must ask back.
- `by` (a question with a key): the numbers of the turns the answer stands on.
- `tags`: what the turn examines, from: `state`, `placement`, `name`, `age`, `speaker`, `mine`, `pronoun`,
  `omitted`, `order` (an unusual order of words), `update` (a later value takes the place of an earlier one),
  `unknown`, `askback`, `outside` (must not change the state), `correction`, `far` (the thing was spoken of more
  than three turns ago), `two` (two things of one word or two talks of things alike).

How a turn is judged:
- a statement: right - the state of the model is the `state`; declined - the model said it did not understand
  and its state is as before the turn; wrong - anything else. For an `outside` turn the `state` is the state
  before it, so "declined" and "right" are both no harm.
- a question: right - the answer has the key (or the model said it does not know for "?", asked back for "??");
  declined - the model said it does not know or did not understand where a key was expected; wrong - another
  answer.

Reported: right, declined and wrong, of all turns and by tag; whole dialogs right; wrong writes in 100 statements;
answers given as sure that are wrong.
