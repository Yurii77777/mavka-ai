"""Compose questions about ability with the same bindings used for real moves."""
import json
from pathlib import Path

from ability import unanswered
from alignment import Alignment
from contextual import symbol
from game import VIEW
from lang.uk import ability as uk
import turn


class Questions:
    def __init__(self, language, parser, introduction):
        self.uk, self.parser, self.speaker = language, parser, introduction.topics.words
        data = json.loads(Path(__file__).with_name("lessons").joinpath("ability.json").read_text(encoding="utf-8"))
        self.operators, projections = {}, []
        for question, task in data["pairs"]:
            verbs, body = uk.separate(language, question, self.speaker)
            # Learn the change of mood independently of which actions
            # this particular course can still perform.
            target = language.encode(task)
            for mode in ("action", "query"):
                words = self.project(body, mode)
                if len(words) == len(target) and all(symbol(x) & symbol(y) for x, y in zip(words, target)):
                    for v in verbs:
                        self.operators.setdefault(v, set()).add(mode)
                    break
            else:
                # Some tasks are requests to find a value. Copy the slots
                # from a demonstrated question with the same participants.
                for match in parser.read(target):
                    if match.frame[0] in VIEW:
                        projections.append((self.project(body, "action"), match))
        self.views = Alignment(((w, m.frame) for w, m in projections), reorder=True)
        self.sources = [m.lesson for _, m in projections]
        self.shapes = Alignment(((tuple(uk.task_shape(words)), frame) for words, frame in parser.lessons
                                 if frame[0] == "do"), reorder=True, transfer=False)
        lessons = [(language.encode(verb), ("skill", task["skill"])) for task in introduction.activities
                   for verb in uk.predicates(language.reader, task["say"])]
        for question, key in data["skills"]:
            _, body = uk.separate(language, question, self.speaker)
            frame = tuple(str(language.reader.num.get(k, k)) for k in key.split())
            lessons.append((uk.numerals(language.reader, language.sequence(body)), frame))
        self.skills = Alignment(lessons, reorder=True)
        # A request to show the skill itself, with or without a bound.
        self.shows = Alignment(((self.requested(question), ("recite", *(str(language.reader.num.get(k, k)) for k in key.split())))
                                for question, key in data["recite"]), transfer=False)
        self.row = ()           # the names of the amounts in the order the lessons showed

    def requested(self, text):
        return uk.numerals(self.uk.reader, self.uk.encode(uk.figures(text)))

    def project(self, body, mode, *, mentions=None):
        if mode == "query":
            return self.uk.sequence(body + ["?"], mentions=mentions)
        return uk.imperative(self.uk.sequence(body, mentions=mentions))

    def fragment(self, text, reading):
        """Incomplete coverage can justify abstention, never an action."""
        modal = self.operators.keys() & reading.content
        if (modal or "@self" in reading.content) and not self.read(text):
            words = uk.task_words(self.uk, text)
            if words:
                if any(self.parser.embedded(words, ("do",))):
                    return "task"
                if "@self" in reading.roles:
                    return "self"

    def in_context(self, text, context):
        """A method question can refer to the actual value still being sought."""
        q = self.read(text)
        if context and q and q[0] == "skill" and q[1][0].frame == ("skill", "ask"):
            goal = unanswered(context, self.parser)
            if goal:
                return "retry", goal
        return q

    @turn.reuse(clone=lambda x: x)
    def read(self, text):
        shown = self.shows.read(self.requested(text))
        if shown:
            return "recite", shown
        parts = uk.separate(self.uk, text, self.speaker)
        if not parts:
            return
        verbs, body = parts
        modes = set().union(*(self.operators.get(v, ()) for v in verbs))
        if not modes:
            # Without a modal, the skill itself can carry person and tense.
            readings = {m.frame: m for v in sorted(verbs)
                        for m in self.skills.read(uk.numerals(self.uk.reader, self.uk.sequence(body + [v])))}
            if len(readings) == 1:
                return "skill", tuple(readings.values())
            return
        if len(modes) != 1:
            return
        mode, = modes
        if mode == "query":
            return "query", " ".join(body) + "?"
        for mentions in (None, []):
            words = self.project(body, mode, mentions=mentions)
            matches = tuple(m for m in self.parser.read(words) if m.frame[0] == "do")
            if not matches:
                matches = tuple(m._replace(lesson=self.sources[m.lesson]) for m in self.views.read(words))
            if matches:
                return "scene", (matches, tuple(mentions or ()))
        task = self.uk.sequence(body)
        skills = self.skills.read(uk.numerals(self.uk.reader, task))
        if len(skills) == 1:
            return "skill", skills
        shape = tuple(uk.task_shape(words))
        if self.shapes.read(shape) or len(shape) == 1 and any(k is None for k, _, _ in shape[0]):
            return "unknown", ()
