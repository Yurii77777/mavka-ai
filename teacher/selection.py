"""Offline experiment in binding participants and measuring rival interpretations."""
from functools import partial

from question import Example, Reader, gate, nearest, trained


def positions(candidates, reserved=-1):
    # An ambiguous mention occupies its position. Skipping it would bind a
    # later participant instead of asking for clarification.
    return [i for i, ids in enumerate(candidates) if ids and i != reserved]


class Relative(Example):
    """Transfer an ordinal within a role, independently of unrelated mentions."""
    __slots__ = ()

    def pattern(self, task):
        label = super().pattern(task)
        if label is None:
            return None
        s, t = label.subject, label.target
        return label._replace(
            subject=positions(self.subjects).index(s) if s >= 0 else s,
            target=positions(self.targets, s).index(t) if t >= 0 else t,
        )

    def bind(self, label):
        def locate(order, candidates, reserved=-1):
            if order < 0:
                return -1
            indices = positions(candidates, reserved)
            # An out-of-range index is a required but unavailable argument.
            return indices[order] if order < len(indices) else len(candidates)

        s = locate(label.subject, self.subjects)
        t = locate(label.target, self.targets, s)
        return super().bind(label._replace(subject=s, target=t))


def relative(x):
    """Only encode eligibility for each role. No identities, facts or source tags."""
    shape = tuple((bool(s), bool(t)) for s, t in zip(x.subjects, x.targets, strict=True))
    layout = [("geometry", shape)]
    layout.extend(("slot-position", i, kind) for i, kind in enumerate(shape))
    return Relative(x.vector + tuple(layout), x.subjects, x.targets)


class Selector(Reader):
    @staticmethod
    def signals(top, gap, fraction, alternatives, scores):
        """Keep scope and interpretation margins separate for calibration.

        When one group is empty reuse the observed margin, so a lack of
        competitors is not treated as infinite support. A negative last
        score difference indicates that the best template could not bind.
        """
        def margin(in_scope):
            return top - max((score for task, score in alternatives.items()
                              if bool(task.subject) == in_scope), default=top - gap)

        return top, margin(False), margin(True), top - float(max(scores)), fraction


def fit(lessons, calibration, *, search=False):
    method = nearest if search else partial(trained, rounds=250)
    reader = Selector(((relative(x), y) for x, y in lessons), method)
    policy = gate((reader.rank(relative(x)), y) for x, y in calibration)
    return reader, policy
