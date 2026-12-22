"""Route prompts to an authored questionnaire, independent of the user's memory."""
from collections import defaultdict
from datetime import date, datetime
from functools import lru_cache
from itertools import combinations, groupby
import json
from math import sqrt
from pathlib import Path
from typing import NamedTuple
from zoneinfo import ZoneInfo

import numpy as np

import intent
import pour
import session
from ability import Check, verified
from portrait import Portrait, elapsed
from lang.uk import intro as uk

LESSONS = Path(__file__).resolve().parent / "lessons"


class Candidates:
    """Compare only readings with the right participants and licensed vocabulary."""
    def __init__(self, examples):
        rows, targets, labels = [], [], {}
        self.support = defaultdict(list)
        self.vocabulary = defaultdict(set)
        for origin, label, (x, content, roles, _) in examples:
            rows.append(x)
            targets.append(labels.setdefault(label, len(labels)))
            self.vocabulary[label].update(content)
            self.support[roles].append((label, frozenset(x), content - roles, origin))
        self.labels = labels
        self.terms = set().union(*(v for k, v in self.vocabulary.items() if k != "outside"))
        self.score = intent.softmax(rows, targets)
        self.frequency = np.log(np.bincount(targets))
        self.parameters = len(set().union(*rows)) * len(labels)

    def choices(self, reading):
        features, content, roles, arguments = reading
        if not content:
            return (), ()
        observed, best = set(features), {}
        for label, example, meaning, origin in self.support.get(roles, ()):
            if label != "outside" and (not arguments <= self.vocabulary[label] or (meaning and content <= roles)):
                continue
            similarity = len(observed & example) / sqrt(len(observed) * len(example))
            if label not in best or best[label][0] < similarity:
                best[label] = (similarity, origin)

        # Abstention is available even without a local negative example.
        best.setdefault("outside", (0., None))
        scores = self.score(features) / sqrt(len(features))
        options, signals = [], []
        for label, (similarity, origin) in best.items():
            index = self.labels[label]
            outside = label == "outside"
            missing = 0 if outside else len(content - self.vocabulary[label])
            options.append((label, origin))
            signals.append((scores[index], self.frequency[index], similarity, missing, outside))
        return options, np.asarray(signals, dtype=float)


def folds(examples):
    """Keep every permutation of a content set on the same side of the split."""
    groups = {}
    return tuple(groups.setdefault(r.content, len(groups) % 5) for _, _, r in examples)


def fit_choices(rows):
    training = []
    for expected, options, signals in rows:
        indices = {label: i for i, (label, _) in enumerate(options)}
        # If no candidate can justify the true label, decline the question.
        training.append((signals, indices.get(expected, indices["outside"])))
    if not training:
        raise ValueError("no competing questionnaire topics for calibration")
    weights = session.fit(training)
    weights.setflags(write=False)
    return weights


def leading(options, signals, weights):
    """Discount a large lead when even the winning lesson is a poor match."""
    if len(options) > 1:
        scores = signals @ weights
        runner, winner = scores.argsort()[-2:]
        if options[winner][0] != "outside":
            similarity = signals[winner, 2]
            return options[winner], float((scores[winner] - scores[runner]) * similarity)


def margin_for(decisions):
    """Maximise sensitivity + specificity on held-out wins, with a strict cutoff."""
    wins = sorted((gap, ok) for gap, ok in decisions if gap > 0)
    good = sum(ok for _, ok in wins)
    bad = len(wins) - good
    if not good:
        return float("inf")
    if not bad:
        return 0.
    # Multiply the objective by good * bad to compare exactly. Each group
    # crosses the boundary as a whole. Prefer rejection on an equal score.
    best = (0, 0.)
    score = 0
    for gap, group in groupby(wins, key=lambda item: item[0]):
        score += sum(-bad if ok else good for _, ok in group)
        best = max(best, (score, gap))
    return best[1]


@lru_cache(maxsize=2)
def calibration(examples):
    """Cross-fit both stages. No held group can influence its own routing weights."""
    split = folds(examples)
    parts = sorted(set(split))

    def predict(*excluded):
        train = [row for f, row in zip(split, examples) if f not in excluded]
        if not any(label == "outside" for _, label, _ in train):
            raise ValueError("missing negative lessons in questionnaire fold")
        model = Candidates(train)
        for f, (_, expected, reading) in zip(split, examples):
            if f in excluded:
                options, signals = model.choices(reading)
                if len(options) > 1:
                    yield f, (expected, options, signals)

    # A model fitted without i and j supplies j's examples for i's router
    # and vice versa. Keep only its small design matrices between fits.
    inner = defaultdict(list)
    for i, j in combinations(parts, 2):
        for f, row in predict(i, j):
            inner[j if f == i else i].append(row)
    training, held = [], []
    for fold in parts:
        weights = fit_choices(inner[fold])
        for _, row in predict(fold):
            training.append(row)
            expected, options, signals = row
            result = leading(options, signals, weights)
            if result and result[1] > 0:
                (label, _), gap = result
                held.append((gap, label == expected))
    margin = margin_for(held)
    summary = []
    for correct in (True, False):
        gaps = [gap for gap, ok in held if ok == correct]
        summary.append((len(gaps), sum(g > margin for g in gaps)))
    return fit_choices(training), margin, tuple(summary)


def routing(examples):
    return calibration(examples)[0]


class Topics(Candidates):
    def __init__(self, words, lessons, contrasts=(), *, encode=None):
        self.words = words
        encode = encode or words
        examples = [(key, row["key"], encode(row["question"])) for (key, _), row in lessons
                    if row["stage"] == "intro:uk"]
        seen = {obs for _, _, obs in examples}
        for (key, _), row in contrasts:
            obs = encode(row["question"])
            if obs not in seen:
                examples.append((key, "outside", obs))
        self.weights, self.margin, self.held = calibration(tuple(examples))
        super().__init__(examples)
        self.parameters += len(self.weights) + 1

    def read(self, text):
        return self.classify(self.words(text))

    def leading(self, reading):
        return leading(*self.choices(reading), self.weights)

    def classify(self, reading):
        result = self.leading(reading)
        if result and result[1] > self.margin:
            return result[0]


def today():
    return datetime.now(ZoneInfo("Europe/Kyiv")).date()


class Skill(NamedTuple):
    name: str
    say: str
    offer: str | None
    limit: int
    checks: tuple

    def report(self):
        return {"limit": self.limit, "checks": self.checks}


def activities(path=LESSONS / "offers.json"):
    return json.loads(path.read_text(encoding="utf-8"))


def measure(trial, tasks):
    for task in tasks:
        tests = task["trials"] if "trials" in task else [(1, task["turns"], task["answer"])]
        checks = tuple(Check(level, answer, trial(lines)) for level, lines, answer in tests)
        yield Skill(task.get("skill") or task["field"], task.get("say", ""), task.get("field"),
                    verified(checks), checks)


def proposed(skills):
    return next((s.offer for s in skills if s.offer and s.limit), None)


def invitation(trial, path=LESSONS / "offers.json"):
    return proposed(measure(trial, activities(path)))


def rehearse(fresh, lines):
    """Use the actual dialogue path. Only a complete, local result counts."""
    scratch = fresh()
    if not lines:
        return None
    for text in lines:
        r = scratch.hear(text) or {}
        if (r.get("from") == "talk" and not r.get("unread") and not r.get("conflict")
                and (r.get("level") == "sure" or r.get("told"))):
            continue
        if (r.get("from") != "play" or r.get("incomplete")
                or r.get("status") not in {"noted", "done", "ask", "answer", "comparison"}):
            return None
    if r.get("from") == "talk":
        return r.get("key")
    if r["status"] in {"answer", "comparison"}:
        return r["text"].rstrip(".")


class Introduction:
    def __init__(self, reader, weights, mode, *, grammar=None, inventory=None, clock=today):
        self.reader, self.mode, self.clock = reader, mode, clock
        self.inventory = inventory
        self.profile = Portrait([LESSONS / "profile.jsonl"])
        self.examples = examples = pour.practice([LESSONS / "intro.jsonl"])
        openings = [row["question"] for _, row in examples if row["key"] == "welcome"]
        # The labelled greeting list is only for stripping a dialogue prefix.
        # Never use it to encode the lessons used for held-out calibration.
        self.topics = Topics(uk.Words(reader, self.profile, openings), examples,
                             pour.practice([LESSONS / "uk.jsonl"]), encode=uk.Words(reader, self.profile))
        self.questions = None
        self.activities = activities()
        self.skills = ()
        self.parameters = {"topics": self.topics.parameters}
        if grammar is not None:
            self.parameters["grammar"] = len(grammar)
        if weights:
            self.parameters["talk"] = len(weights["w"]) + int("b" in weights)

    def verify(self, fresh):
        self.skills = tuple(measure(lambda lines: rehearse(fresh, lines), self.activities))

    @property
    def offer(self):
        return proposed(self.skills)

    def answer(self, text, previous=None, *, after_name=False, reading=None, context=None):
        question = self.questions and self.questions.in_context(text, context)
        if question and question[0] == "retry":
            return None  # A concrete open goal takes precedence over a general topic.
        if question and question[0] == "recite":
            return self.recite(question[1][0])
        match = self.topics.classify(reading or self.topics.words(text))
        if not match:
            if question and question[0] in {"skill", "unknown"}:
                choices = question[1]
                return self.assess(choices[0] if choices else None)
            return None
        topic, lesson = match
        if topic == "second":
            if not after_name:
                return None
            topic = "name"
        if topic == "backcontact":
            if previous not in ("author", "maker", "identify", "contact", "tools", "whyname"):
                return None
            topic = "contact"
        if topic == "evidence":
            if previous in (None, "speaker"):
                return None
            if previous.startswith("skill:"):
                return self.assess(None, explain=previous)
            if previous in ("welcome", "name", "latin", "nature", "address"):
                topic = "whyname"

        by, measurements = {}, {}
        def read(path):
            value = self.profile.read(path)
            for key in value.by:
                by[key] = self.profile.source(key)
            return value.items

        def observation(field):
            if field == "skills":
                measurements[field] = {s.name: s.report() for s in self.skills}
                return uk.skills(self.reader, self.skills)
            if field == "offer":
                measurements[field] = self.offer
                return read(self.offer)[0] if self.offer else uk.FALLBACK
            if field == "memory":
                measurements[field] = self.mode
                return read("play_memory")[0] if self.mode == "game" else uk.MEMORY[self.mode]
            if field == "parameters":
                measurements[field] = self.parameters.copy()
                return uk.parameters(self.parameters)
            if field == "size":
                counts = self.inventory() if self.inventory else None
                measurements[field] = counts
                return uk.size(counts)
            start = date.fromisoformat(read("created")[0])
            if field == "birthday":
                return uk.birthday(self.reader, start)
            if field != "age":
                raise KeyError(field)
            now = self.clock()
            measurements["today"] = now.isoformat()
            return uk.age(elapsed(start, now) if now >= start else None)

        text = uk.reply(topic, previous, self.mode, read, observation)
        status = "locked" if topic == "rename" else "answer"
        evidence = [{"id": k, "origin": origin} for k, origin in by.items()]
        return {"from": "profile", "format": "questionnaire", "topic": topic,
                "text": text, "key": text, "level": "sure",
                "evidence": evidence, "observed": measurements, "lesson": lesson,
                "status": status, "values": (self.profile.one("name").casefold(),) if topic == "name" else (),
                "by": tuple(by), "incomplete": False}

    def recite(self, match):
        """Show a skill as far as the trials of this start proved it, never further."""
        out = self.assess(match)
        skill = next((s for s in self.skills if s.name == match.frame[1]), None)
        row = self.questions.row[:skill.limit] if skill else ()
        if row:
            target = out["observed"]["target"]
            short = target is not None and target > len(row)
            shown = row[:target] if target else row
            text = uk.recited(self.reader, skill, shown, short)
            out.update(text=text, key=text, level="sure", status="answer")
        return out

    def assess(self, match, *, explain=None):
        name = match.frame[1] if match else "unknown"
        if explain:
            name = explain.partition(":")[2]
        skill = next((s for s in self.skills if s.name == name), None)
        goal = match.frame[2:] if match else ()
        target = int(goal[0]) if goal and goal[0].isdecimal() else None
        supported = bool(skill and skill.limit and (target is None or target <= skill.limit))
        words = uk.assessment(self.reader, skill, target, bool(explain))
        observed = {name: skill.report()} if skill else {}
        known = supported or explain
        return {"from": "profile", "topic": "evidence" if explain else "skill:" + name,
                "text": words, "key": words if known else "", "level": "sure" if known else "none",
                "evidence": [], "observed": {"skills": observed, "target": target},
                "lesson": f"ability:{match.lesson}" if match else None,
                "status": "answer" if known else "unverified", "values": (),
                "by": (), "incomplete": False}
