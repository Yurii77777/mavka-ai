"""Keep open diagnostic prompts apart from lessons. Never use answers or predictions."""
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import re


def material(folder):
    """Include the extra negatives and tasks seen by the dialogue, beyond topic lessons."""
    def data(name):
        return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))

    # Removing a lesson never makes its prompt unseen again.
    exposed = Path(__file__).resolve().parents[1] / "results" / "retired-prompts.tsv"
    for line in exposed.read_text(encoding="utf-8").splitlines():
        name, text = line.split("\t")
        yield name, text
    for name in ("intro", "uk", "objects-uk", "object-language", "object-taxa"):
        with (folder / (name + ".jsonl")).open(encoding="utf-8") as rows:
            for item in map(json.loads, rows):
                if "question" in item["record"]:
                    yield item["id"], item["record"]["question"]
    ability = data("ability")
    for i, row in enumerate(ability["pairs"]):
        for text in row:
            yield f"ability:{i}", text
    for i, (text, _) in enumerate(ability["skills"]):
        yield f"skill:{i}", text
    for i, task in enumerate(data("offers")):
        for _, turns, _ in task["trials"]:
            for text in turns:
                yield f"trial:{i}", text
    for i, row in enumerate(data("follow")):
        for text in [*row["setup"], row["change"], row["question"], *(q for q, _ in row["observations"])]:
            yield f"follow:{i}", text
    for i, (_, text, _) in enumerate(data("selection")["lessons"]):
        yield f"selection:{i}", text


class Prompt:
    """A conservative exclusion policy, separate from the model and its training."""
    def __init__(self, text, encode):
        self.text = " ".join(re.findall(r"\w+", text.casefold().replace("’", "'").replace("ʼ", "'")))
        reading = encode(text)
        self.content = reading.content
        self.words = Counter(k for k in reading.features if isinstance(k, str))

    def overlap(self, other):
        if self.text == other.text:
            return "exact"
        if self.content and self.content == other.content:
            return "content"
        # Ignore word order and allow a single word edit after three shared lemmas.
        shared = (self.words & other.words).total()
        longest = max(self.words.total(), other.words.total())
        if shared and (shared == longest or shared >= 3 and shared + 1 == longest):
            return "lemmas"
        # Four fifths of characters in common blocks. SequenceMatcher can be
        # asymmetric, so take the union. This threshold only removes examples.
        a = SequenceMatcher(None, self.text, other.text, autojunk=False)
        if a.real_quick_ratio() >= .8 and a.quick_ratio() >= .8:
            if a.ratio() >= .8 or SequenceMatcher(None, other.text, self.text, autojunk=False).ratio() >= .8:
                return "similar"


def partition(encode, known, exams):
    """Keep the first example. Even an excluded prompt remains exposed to later sets."""
    prior = [(name, Prompt(text, encode)) for name, text in known]
    for part, rows in exams:
        chosen, excluded = [], []
        for n, line in enumerate(rows, 1):
            columns = line.split("\t")
            if len(columns) < 2 or not columns[1].strip():
                raise ValueError(f"{part}:{n} needs a prompt in the second column")
            q = Prompt(columns[1], encode)
            matches = [(SequenceMatcher(None, q.text, p.text, autojunk=False).ratio(), source, reason)
                       for source, p in prior if (reason := q.overlap(p))]
            if matches:
                _, source, reason = max(matches)
                excluded.append((part, n, source, reason))
            else:
                chosen.append(line)
            prior.append((f"{part}:{n}", q))
        yield part, chosen, excluded
