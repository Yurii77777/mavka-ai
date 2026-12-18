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
        if len(groups) < 2:
            return
        total = math.fsum(mass[a] for a in known)
        for value, weights in groups.items():
            subtotal = math.fsum(weights)
            updated = dict(mass)
            for a, label in known.items():
                # Compute the share first. Dividing by a rounded prior
                # can put a singleton just above one for a very rare reply.
                share = mass[a] / subtotal if label == value else 0.
                updated[a] = ((1. - self.reliability) * mass[a]
                              + self.reliability * min(1., total) * share)
            yield value, subtotal / total, updated


@dataclass(frozen=True)
class Check:
    question: Question
    support: dict
    gain: float

    @property
    def choices(self):
        return tuple(self.support)

    @property
    def cost(self):
        return self.question.cost * len(self.support)

    def observe(self, mass, reply):
        """An unrecognized or missing reply contributes no evidence."""
        if reply not in self.support:
            return mass
        return next((after for value, _, after in self.question.outcomes(mass)
                     if value == reply), mass)


def select(mass, questions, error_cost=1., *, can_answer=None, corruption=0.):
    """Value one observation relative to the current decision.

    A reading with no proof pays nothing. Its probability stays in the
    distribution, even when all the other readings have proofs. For each
    reply allow an arbitrary channel on a 'corruption' fraction of inputs.
    Charge every other state for possibly sending this reply. Summing
    these local bounds is conservative when several options are offered.
    """
    if not 0 <= corruption <= 1:
        raise ValueError("expected a corruption fraction in [0,1]")

    def usable(a):
        return a is not None and (can_answer is None or can_answer(a))

    now = decide(mass, error_cost)
    if not usable(now.subject):
        now = Decision(None, 0.)

    best = None
    for q in questions:
        # A reply outside the menu leads to abstention. Each offered reply
        # therefore pays for itself independently of the other menu entries.
        support, improvements = {}, []
        for reply, p, after in q.outcomes(mass):
            # Compare both actions in the same posterior. Equal actions
            # must yield exactly zero gain, even with free questions.
            fixed = _value(after[now.subject], error_cost) if now.subject is not None else 0.
            action = decide(after, error_cost)
            weight = (1. - corruption) * p
            misleading = corruption * (1. - mass.get(action.subject, 0.))
            net = weight * action.utility - error_cost * misleading - q.cost
            if net > 0 and not usable(action.subject):
                net = 0.
            if net > 0:
                # Least posterior support when all other states can send
                # this reply and the intended state can stay silent.
                support[reply] = weight * after[action.subject] / (weight + misleading)
            improvements.append(max(0., net) - weight * fixed)
        gain = math.fsum(improvements) - corruption * now.utility
        if support and gain > 0 and (best is None or gain > best.gain or
                         (gain == best.gain and q.name < best.question.name)):
            best = Check(q, support, gain)
    return best
