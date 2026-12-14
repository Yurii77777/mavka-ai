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
    if not all(math.isfinite(p) and p >= 0 for p in mass.values()) or not math.isclose(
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
    """A categorical attribute, the cost of asking and the chance of a reliable reply."""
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
        if len(groups) < 2:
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
    gain: float

    def observe(self, mass, reply):
        """An unrecognized or missing reply contributes no evidence."""
        return next((after for value, _, after in self.question.outcomes(mass)
                     if value == reply), mass)


def select(mass, questions, error_cost=1.):
    """One-step value of information relative to the best current action."""
    now = decide(mass, error_cost).subject

    def improvement(after):
        # Compare actions on the same posterior. A check that never changes
        # the action has exactly zero benefit, even at a zero query cost.
        fixed = _value(after[now], error_cost) if now is not None else 0.
        return decide(after, error_cost).utility - fixed

    best = None
    for q in questions:
        gain = math.fsum(p * improvement(after) for _, p, after in q.outcomes(mass)) - q.cost
        if gain > 0 and (best is None or gain > best.gain or
                         (gain == best.gain and q.name < best.question.name)):
            best = Check(q, gain)
    return best
