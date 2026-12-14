"""Learn which named object a question is about, independently of answer retrieval."""
from collections import Counter
from dataclasses import dataclass
import math

import ground


@dataclass(frozen=True)
class Candidate:
    features: tuple
    kind: str
    descriptors: frozenset

    def marks(self):
        if self.kind:
            yield ("kind", self.kind)
        for term in self.descriptors:
            yield ("description", term)


def fit(lessons):
    """A lesson contains the first operation, name candidates and intended identity.

    Learn how much more often a mark occurs with the operation than expected
    under independence. During fitting, leave this lesson out of both the
    joint and marginal counts. Identifiers never enter a feature vector.
    """
    lessons = list(lessons)
    roles, marks, joint = Counter(), Counter(), Counter()
    for action, options, target in lessons:
        if target in options:
            roles[action] += 1
            for mark in options[target].marks():
                marks[mark] += 1
                joint[action, mark] += 1
    total = sum(roles.values())

    def describe(action, options, leave_out=None):
        held = set(options[leave_out].marks()) if leave_out in options else set()
        remove = int(leave_out in options)
        base = (roles[action] + 1 - remove) / (total + 1 - remove)

        def lift(mark):
            observed = joint[action, mark] - (mark in held)
            predicted = base * (marks[mark] - (mark in held))
            return math.log1p(observed) - math.log1p(predicted)

        def features(item):
            scores = [lift(("description", t)) for t in item.descriptors]
            return (*item.features, bool(item.kind), lift(("kind", item.kind)),
                    max(scores, default=0.), math.fsum(scores) / max(1, len(scores)))

        return {a: features(item) for a, item in options.items()}

    weights = ground.fit((describe(action, options, target), target)
                         for action, options, target in lessons)

    def read(action, options):
        return ground.probabilities(weights, describe(action, options))

    return read
