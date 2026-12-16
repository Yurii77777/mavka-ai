"""Interpret a question about the addressee independently of the user's memory."""
from collections import defaultdict
from datetime import date, datetime
import json
from math import sqrt
from pathlib import Path
from typing import NamedTuple
from zoneinfo import ZoneInfo

import numpy as np

import intent
import pour
from ability import Check, verified
from portrait import Portrait, elapsed
from lang.uk import intro as uk

LESSONS = Path(__file__).resolve().parent / "lessons"


class Topics:
    """Compare only readings with the right participants and licensed vocabulary."""
    def __init__(self, words, lessons, contrasts=()):
        self.words = words
        rows, targets, labels = [], [], {}
        self.support = defaultdict(list)
        self.vocabulary = defaultdict(set)
        examples = [(key, row["key"], words(row["question"])) for (key, _), row in lessons
                    if row["stage"] == "intro:uk"]
        seen = {obs for _, _, obs in examples}
        for (key, _), row in contrasts:
            obs = words(row["question"])
            if obs not in seen:
                examples.append((key, "outside", obs))
        for origin, label, (x, content, roles, _) in examples:
            rows.append(x)
            targets.append(labels.setdefault(label, len(labels)))
            self.vocabulary[label].update(content)
            self.support[roles].append((label, frozenset(x), content - roles, origin))
        self.labels = labels
        self.terms = set().union(*(v for k, v in self.vocabulary.items() if k != "outside"))
        self.score = intent.softmax(rows, targets)
        self.prior = .5 * np.log(np.bincount(targets))
        self.parameters = len(set().union(*rows)) * len(labels)

    def read(self, text):
        return self.classify(self.words(text))

    def classify(self, reading):
        features, content, roles, arguments = reading
        if not content:
            return None
        observed, best = set(features), {}
        for label, example, meaning, origin in self.support.get(roles, ()):
            # Keep all names, nominal arguments and numbers accounted for.
            # Roles alone cannot stand in for a missing predicate.
            if label != "outside" and (not arguments <= self.vocabulary[label] or (meaning and content <= roles)):
                continue
            similarity = len(observed & example) / sqrt(len(observed) * len(example))
            if label not in best or best[label][0] < similarity:
                best[label] = (similarity, origin)
        if not best:
            return None

        # Temper the effect of unequal numbers of lessons per topic. A close
        # demonstration adds local evidence. An outside reading always competes.
        scores = self.score(features) / sqrt(len(features)) - self.prior
        # Missing information can weaken a claim but never weaken abstention.
        abstain = scores[self.labels["outside"]] + 4 * best.pop("outside", (0,))[0]
        ranked = [(scores[self.labels[k]] + 4 * sim - 2 * len(content - self.vocabulary[k]), k)
                  for k, (sim, _) in best.items()]
        ranked.extend(((abstain, "outside"), (0, "outside")))
        (high, label), (low, _) = sorted(ranked, reverse=True)[:2]
        if label != "outside" and high - low > 1:
            return label, best[label][1]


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
        self.topics = Topics(uk.Words(reader, self.profile, openings), examples,
                             pour.practice([LESSONS / "uk.jsonl"]))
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
        return {"from": "profile", "topic": topic, "text": text, "key": text, "level": "sure",
                "evidence": evidence, "observed": measurements, "lesson": lesson,
                "status": status, "values": (self.profile.one("name").casefold(),) if topic == "name" else (),
                "by": tuple(by), "incomplete": False}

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
