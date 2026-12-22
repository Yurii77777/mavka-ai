"""Counting stories in the chat: how many are right, how many are honestly not known, and how many are false.

    python teacher/counting.py STORE TOKENIZER [CASES]

Every task is told twice: one sentence a turn, and as one message.
A trap has the old number for an answer, or none. Saying that one does not know is no error.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hear

CASES = HERE / "trials" / "counting" / "cases.json"
WORDS = {0: r"жодн\w+|нуль", 1: r"од(ин|на|не|ну)", 2: r"дв(а|і)", 3: "три"}


def said(text):
    """The number of a plain answer. Several numbers or other words give none."""
    if re.search(r"\d", text):
        return -1                      # a number from nowhere
    found = [n for n, form in WORDS.items() if re.fullmatch(rf"({form})\.?", text.strip().lower())]
    return found[0] if found else None


def run(store, tokenizer, path=CASES, out=print):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    hub = hear.hub(store, tokenizer, memory=":memory:", remember=":memory:")    # as in the chat
    totals, session = defaultdict(Counter), 0
    try:
        for name, turns, answer in [*data["tasks"], *(("trap", *row) for row in data["traps"])]:
            for way, lines in (("turns", turns), ("message", [" ".join(turns)])):
                session += 1
                replies = [hear.words(hub.hear(f"exam{session}", line, session_id=session)) for line in lines]
                number = said(replies[-1])
                verdict = "silent" if number is None else "right" if number == answer else "false"
                totals[name, way][verdict] += 1
                if verdict != "right":
                    out(f"{verdict:7}{name:6}{way:8}" + " | ".join(f"{a} > {b}" for a, b in zip(lines, replies)))
    finally:
        hub.close()
    for (name, way), row in totals.items():
        out(f"{name:6}{way:8}" + "  ".join(f"{k} {row[k]}" for k in ("right", "silent", "false")))
    return totals


if __name__ == "__main__":
    run(*sys.argv[1:4])
