"""Choose one informative observation before looking for an answer.

The states are mutually exclusive readings. None denotes a reading outside
the list. Only evidence about intent changes this distribution. A proof
failure is not an observation about intent.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Decision:
    subject: object
    utility: float


def _value(p, cost):
    return p - cost * (1. - p)


def decide(mass, error_cost=1.):
    """Gain one for the intended reading, lose error_cost for a different one."""
    if not math.isfinite(error_cost) or error_cost <= 0:
        raise ValueError("expected a positive finite error cost")
    if not all(0 <= p <= 1 for p in mass.values()) or not math.isclose(
            math.fsum(mass.values()), 1.):
        raise ValueError("expected a distribution over readings")
    best = max((p for a, p in mass.items() if a is not None), default=0.)
    value = _value(best, error_cost)
    winners = [a for a, p in mass.items() if a is not None and p == best]
    if value > 0 and len(winners) == 1:
        return Decision(winners[0], value)
    return Decision(None, 0.)


@dataclass(frozen=True)
class Question:
    """A categorical attribute, cost per displayed option and reply reliability."""
    name: str
    values: dict
    cost: float
    reliability: float = 1.

    def outcomes(self, mass):
        """Yield (reply, predictive probability, updated distribution).

        Missing attributes, unlisted readings and uninformative replies
        predict the same distribution as the marginal of known attributes.
        This leaves the weight of an unknown attribute unchanged.
        """
        if not math.isfinite(self.cost) or self.cost < 0 or not 0 <= self.reliability <= 1:
            raise ValueError("invalid observation cost or reliability")
        known = {a: self.values[a] for a, p in mass.items()
                 if p > 0 and a is not None and self.values.get(a) is not None}
        groups = {}
        for a, value in known.items():
            groups.setdefault(value, []).append(mass[a])
        if len(groups) < 2 or self.reliability == 0:
            return
        total = math.fsum(mass[a] for a in known)
        for value, weights in groups.items():
            prior = math.fsum(weights) / total
            updated = dict(mass)
            for a, label in known.items():
                informative = mass[a] / prior if label == value else 0.
                updated[a] += self.reliability * (informative - mass[a])
            yield value, prior, updated


@dataclass(frozen=True)
class Check:
    question: Question
    choices: tuple
    gain: float

    @property
    def cost(self):
        return self.question.cost * len(self.choices)

    def observe(self, mass, reply):
        """An unrecognized or missing reply contributes no evidence."""
        if reply not in self.choices:
            return mass
        return next((after for value, _, after in self.question.outcomes(mass)
                     if value == reply), mass)


def select(mass, questions, error_cost=1., *, can_answer=None):
    """Value one observation relative to the current decision.

    A reading with no proof pays nothing. Its probability stays in the
    distribution, even when all the other readings have proofs.
    """
    def usable(a):
        return a is not None and (can_answer is None or can_answer(a))

    now = decide(mass, error_cost).subject
    if not usable(now):
        now = None

    best = None
    for q in questions:
        # A reply outside the menu leads to abstention. Each offered reply
        # therefore pays for itself independently of the other menu entries.
        choices, improvements = [], []
        for reply, p, after in q.outcomes(mass):
            # Compare both actions in the same posterior. Equal actions
            # must yield exactly zero gain, even with free questions.
            fixed = _value(after[now], error_cost) if now is not None else 0.
            action = decide(after, error_cost)
            net = p * action.utility - q.cost
            if net > 0 and not usable(action.subject):
                net = 0.
            if net > 0:
                choices.append(reply)
            improvements.append(max(0., net) - p * fixed)
        gain = math.fsum(improvements)
        if gain > 0 and (best is None or gain > best.gain or
                         (gain == best.gain and q.name < best.question.name)):
            best = Check(q, tuple(choices), gain)
    return best
