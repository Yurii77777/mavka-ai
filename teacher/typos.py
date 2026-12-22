"""Measure how misspelled words are put right. The mistakes are made by chance, not chosen.

Every sentence that she reads gets one random slip in one random word: a
letter lost, added, changed, or two swapped. A second run puts a word that
does not exist in the place of a word: there is nothing to put right there,
and a question about it is a false alarm.

    .venv/bin/python -I teacher/typos.py data/kb data/tok.json [slips of a sentence=6] [seed=1]
"""
from collections import Counter
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kb"), str(HERE.parent)]
CASES = HERE / "trials" / "typos" / "cases.json"


def slip(rng, word, letters):
    i, kind = rng.randrange(1, len(word)), rng.randrange(4)
    if kind == 0:
        return word[:i] + word[i + 1:]
    if kind == 1:
        return word[:i] + rng.choice(letters) + word[i:]
    if kind == 2:
        return word[:i] + rng.choice(letters) + word[i + 1:]
    return word[:i - 1] + word[i] + word[i - 1] + word[i + 1:]


def main(argv):
    import hear
    from lang.uk import recall, utter
    store, tok, *rest = argv
    times, seed = (int(x) for x in (rest + ["6", "1"][len(rest):]))
    book, rng = json.loads(CASES.read_text(encoding="utf-8")), random.Random(seed)
    hub = hear.hub(store, tok, memory=":memory:", remember=":memory:")
    known = hear.Reader().m.word_is_known
    letters = recall.LETTERS.replace("'", "")
    count, talk = {"slip": Counter(), "new word": Counter()}, 0

    def say(text):
        nonlocal talk
        talk += 1
        user = f"u{talk}"                       # nobody has a memory of an earlier case
        reply = hub.hear(user, text, session_id=0) or {}
        hub.forget(user)
        return reply

    try:
        for text in book["sentences"]:
            if not hear.Conversation.grounded(say(text)):
                print("not read even when right:", text)
                continue
            words = [w for w in utter.words(text) if len(w) >= 4 and w.isalpha()]
            for n in range(times):
                word = rng.choice(words)
                wrong = slip(rng, word, letters)
                if wrong == word:
                    continue
                reply = say(text.replace(word, wrong, 1))
                fix = reply.get("asks", {}).get("spelling")
                if fix:
                    right = {wrong.lower(): word.lower()} in fix
                    verdict = "wrong question" if not right else "right question" if len(fix) == 1 else "right among two"
                elif known(wrong.lower()):
                    verdict = "another real word"
                elif hear.Conversation.grounded(reply):
                    verdict = "read as it is"
                else:
                    verdict = "not put right"
                count["slip"][verdict] += 1
                if verdict in ("wrong question", "not put right"):
                    print(verdict, "|", wrong, "|", word, "|", fix, "|", hear.words(reply)[:70])
                if n % 3 == 0:
                    made = "".join(rng.choice(book["syllables"]) for _ in range(3))
                    reply = say(text.replace(word, made, 1))
                    fix = reply.get("asks", {}).get("spelling")
                    count["new word"]["false alarm" if fix else "no question"] += 1
                    if fix:
                        print("false alarm |", made, "|", fix)
    finally:
        hub.close()
    for name, table in count.items():
        print(name, sum(table.values()), dict(table.most_common()))


if __name__ == "__main__":
    main(sys.argv[1:])
