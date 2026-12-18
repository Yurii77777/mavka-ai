"""Rank interpretations without letting them read each other's state."""
from typing import NamedTuple

from contextual import BEFORE
from episode import Reply
from game import COMPLETED, VIEW


class Bid(NamedTuple):
    """Ordered criteria. Confidence only breaks ties between comparable proposals."""
    requested: bool
    feasible: bool
    grounded: bool
    current: bool
    confidence: float


class Attempt(NamedTuple):
    reply: Reply
    frames: tuple = ()
    aligned: bool = False
    example: int | None = None

    @property
    def roles(self):
        return {x for f in self.frames for x in f[2:] if x not in ("?", "_", None)}

    @property
    def kinds(self):
        return {f[0] for f in self.frames}

    @property
    def literal(self):
        roles = self.roles
        return (self.aligned and bool(roles) and not self.reply.incomplete
                and self.reply.status in {"noted", "answer", "missing"}
                and all(k in VIEW or k in ("fact", "deny", "seen") for k in self.kinds)
                and all(not x.startswith("@") for x in roles))

    def assess(self, before, after, *, current, tentative):
        """Score the observed outcome against the state before this attempt."""
        r, kinds = self.reply, self.kinds
        if r.status == "unread" or r.incomplete:
            return None
        active = current and not tentative
        scene = before.scene
        # Profile rows and the newly proposed writes cannot support their own acceptance.
        proof = any(i < len(scene.history) and scene.history[i].source for i in r.by)
        arguments = self.roles
        # A query can be about a participant such as @self. In a new
        # statement the pronoun alone does not connect the two events.
        if not kinds.intersection(VIEW):
            arguments = {x for x in arguments if not x.startswith("@")}
        related = any(step.source and arguments.intersection(step.event[1:]) for step in scene.history)
        fulfilled = r.status in COMPLETED or r.status == "ready"
        changed = len(after.scene.history) > len(scene.history)
        # An observation can rule out an earlier answer. A query grounded
        # in the active scene stays there even when no replacement is known.
        continuing = active and (kinds.intersection({"why", "fill"}) or after.question or after.preview
                                 or proof and kinds.intersection(VIEW))
        historical = bool(kinds.intersection(VIEW)) and after.scope.moment == BEFORE and related
        direct = bool(kinds.intersection({"do", "plan", "open", "close", "probe"}) or continuing or historical)
        if tentative and (kinds.intersection({"open", "close", "why"})
                          or not fulfilled and not historical and r.status != "clarify"
                          and not proof):
            return None
        # A shared name can support a question. For a new write the
        # operation itself must also be grounded in a demonstration.
        grounded = proof or related and (changed and self.aligned or not fulfilled)
        # A live slot offers a useful question even before there is a fact.
        # Treat indistinguishable readings as tied, with equal shares.
        can_ask = bool(after.pending or after.question and not after.question.resolved)
        if not (direct or grounded or fulfilled and self.aligned or can_ask):
            return None
        alternatives = after.question.live if after.question else self.frames
        confidence = 1 / len(alternatives) if can_ask and alternatives else float(self.aligned)
        return Bid(direct, fulfilled, grounded, active or grounded and not tentative, confidence)


class Dialogue(NamedTuple):
    """Only carry words from the current input across the boundary."""
    bid: Bid
    names: frozenset
    literal: bool


def referents(choices):
    for reading, _ in choices:
        yield reading["subject"]
        value = reading.get("value") or {}
        if "thing" in value:
            yield value["thing"]


def dialogue(talk, clauses, profile, *, started, active):
    """Read-only fit to this speaker's dialogue. None reserves a private turn."""
    choices = [got for c in clauses if (got := talk.choose(c))]
    mentions = list(referents(choices))
    spoken = [m for c in clauses for m in c.get("spoken", ())]
    if (any(m.get("mine") for m in mentions + spoken)
            or any(r["subject"]["how"] == "speaker" for r, _ in choices)):
        return None
    complete = bool(choices) and len(choices) == len(clauses)
    familiar = complete and any(talk.bind(m)[0] in ("one", "many") for m in mentions)
    statement = complete and all(r["act"] != "ask" for r, _ in choices)
    ready = statement or familiar or profile
    confidence = min((p for _, p in choices), default=0.) if complete else 0.
    # New statements after an interruption belong to the conversation.
    # A question may still refer to an earlier action with actual evidence.
    current = ready and (not started or statement and not active)
    ordinary = Bid(False, ready, familiar or profile, current, 1. if profile else confidence)
    literal = complete and all(m["how"] == "noun" and not m.get("called") for m in mentions)
    names = frozenset(name for m in spoken for name in m.get("names", ()))
    return Dialogue(ordinary, names, literal)


def connected(turns, roots):
    """Indices in the connected component of the requested participants."""
    index = {}
    for i, roles in enumerate(turns):
        for role in roles:
            index.setdefault(role, []).append(i)
    todo, keep = list(roots), set()
    while todo:
        for i in index.pop(todo.pop(), ()):
            if i not in keep:
                keep.add(i)
                todo.extend(turns[i])
    return sorted(keep)
