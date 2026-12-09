# The language lives apart (lang/)

The core (`kb/`) knows no word of any language: knowledge and its language are kept apart. What the core needs of a language
it asks a **language pack**, and holds none of it. `lang/guard.py` fails on a Cyrillic letter (U+0400-052F, 1C80-1C8F,
2DE0-2DFF, A640-A69F) in a literal of `kb/*.py`, a bytes literal read as UTF-8 too. It reads literals and runs nothing. Not seen:
a letter made at run time (`chr()`, joined parts, other encodings), other alphabets, comments, `*_test.py`, C files, a self-test
only its own `__main__` names (one reached as `import m as x` stays exempt). It stops an oversight, not a word hidden on purpose.

## The three layers

| layer | where | what it holds | what it must not hold |
|---|---|---|---|
| the language | `lang/<name>/` | how words are cut, keyed, inflected; which case answers which question; what a verb governs; how an answer is said | anything about the world; weights fitted on answers; lists of words written from examples of an examination |
| knowledge | `data/kb/` (the typed store) | things, claims with witnesses, texts, links | a rule of a language |
| a talk | `kb/own.py`, in memory, a user's own | what one user said | anything of another user or of the world's store |

In the pack lives the **interpreter** of a user's words (`lang/uk/utter.py`, `lang/uk/meanings.jsonl`):
it uses the grammar, and it is not grammar. That a verb of naming says a name, that "рік" after a number says an
age, how a place is said back - these are choices of what this reader looks for, and they are kept with it.

## Where grammar comes from

1. A rule learnt by heart, written as a constant: `lang/uk/grammar.jsonl` (the questions of the cases with
   their prepositions, the adverbs of place, the words that deny, the conjunctions that hang one sentence on
   another, the numerals, the parenthetic phrases).
2. A dictionary that says it: VESUM: the forms of a word, their cases, which cases a verb and a preposition
   govern. The table of verbs, made from it, is `lang/uk/government.json`. A verb the dictionary does not mark is **unknown**, not intransitive.
3. Never: the texts of the store (how people write is not the norm), a list of verbs written from examples.

## What a pack answers (`lang/__init__.py`)

| asked | answer | who asks |
|---|---|---|
| `stem(word)` | the key a word is looked up by | every index: `kb/pour.py`, `kb/kb.py`, `kb/spread.py`, `kb/compose.py` (through `kb/common.py`, which keeps the keys cut) |
| `STOP` | the words of a question that name nothing | `kb/kb.py` |
| `ask_kind(q)`, `ask_class(q)` | what a question asks for | `kb/kb.py` (`kind2`, `qtype`) |
| `say(q, kind, key)` | the answer as a sentence | `kb/kb.py` (`say`) |
| `first_form(forms, title words)` | the nominative, of the forms that were read | `kb/kb.py` (`lemma`) |
| `fold(text)`, `SIZES` | spellings the measure does not tell apart; the words of size after a number | `kb/mark.py` |
| `MARK` | the name of the mark concept | `kb/typed.py` (`IS`) |
| `T`, `ASK` | what a tool prints for a person; its warm-up questions | tools run by hand; `kb/same.py` |

A store is built with the keys of one pack and read with the same: `data/kb/lang.json` names the pack and the way
of its keys (`STEMS`), and a store read with another is refused (`kb/common.py`, `language`). A store with no such
file is not checked: it is read with any pack. The file is written once, when a new store is made (`kb/pour.py`).

## Said plainly: what `lang/uk` is today

It is the **legacy** pack. The stemmer (a list of endings, six letters), the list `STOP` (it has "автор" beside the
prepositions), the kinds of a question and the sentence of an answer by patterns of words were moved out of the core
**unchanged**, so no answer changes (results/clean.txt). They are not school grammar. They stay because every
index of the 11 GB store holds their keys and the models were fitted on them. They go when the store is rebuilt
with keys of the dictionary: a later step, measured first on names alone.

`kb/think.py`, an old tool that cut a question by hand-written patterns of Ukrainian words, was removed: the stack
(`kb/compose.py`) does its chains, not its differences and comparisons. The forms of pronouns (98 rows of the table `form`) and the agreement of a thing (the
table `referent`) lie in the store of the world (`kb/world.py`) and in `kb.sqlite`: typed records of the teacher.

## The order of the work (after the consultation of 2026-12-08)

0. The control is frozen: every answer (`kb/same.py`), every reading of a user's words (`teacher/hear_same.py`).
1. The language behind a pack, no answer changes, no store rebuilt. **Done here.**
2. The dictionary in shadow, on titles and names alone: does it find the right thing more often?
3. One transactional store on a closed subset: an update changes every way of finding a record, or none.
4. A bounded read on the same subset: half the bytes from a cold disk, no worse answers.
5. A period of validity, on one dated source.
6. The whole store built in shadow, switched by one pointer.
7. Only then: keys of the dictionary through the whole store.

A sealed examination is for a decision to release: the old and the new run on the same fresh material.
Moving code, crashes of a database and a measure of the disk need none.
