"""Transactions over one text-only play session. Inputs are aligned frames."""
from copy import copy
from dataclasses import dataclass, field, replace
from itertools import product
from episode import Scene, Reply, kind
from working import Question
from contextual import Scope, NOW
from ability import Preview

COMPLETED = frozenset({"noted", "closed", "answer", "groups", "comparison",
                       "proof", "plans", "empty", "partial", "done", "unsure"})

VIEW = {
    "get": lambda s, scale, r, *args: s.project(r, args),
    "all": lambda s, scale, r, hole, x: s.inventory(r, x),
    "last": lambda s, scale, r, *args: s.project(r, args, True),
    "root": lambda s, scale, r, x, hole: s.walk(r, x),
    "group": lambda s, scale, r: s.group(r),
    "count": lambda s, scale, r, which, x: s.quantity(scale, r, x, which),
    "compare": lambda s, scale, r, x, y: s.compare(scale, r, x, y),
}


@dataclass
class Context:
    scene: Scene = field(default_factory=Scene)
    focus: tuple = ()
    previous: tuple = ()
    scope: Scope = Scope()
    evidence: tuple = ()
    pending: tuple = ()
    prompt: tuple = ()
    question: Question | None = None
    preview: Preview | None = None
    parent: "Context | None" = None
    alias: tuple = ()

    def copy(self):
        return replace(self, scene=self.scene.copy())

    def attend(self, roles):
        self.focus = tuple(dict.fromkeys(x for x in roles if x not in ("?", "_")))


class Game:
    def __init__(self, model, scale, profile, allowed, agrees, limit=256, fits=None):
        self.model = model
        self.scale = scale
        self.profile = tuple(profile)
        self.allowed = tuple(allowed)
        self.agrees = agrees
        self.fits = fits
        self.limit = limit
        self.context = Context()
        for row in self.profile:
            self.context.scene.record(row, (row,))

    def fork(self):
        # play() already copies the scene for changes. Rejection and
        # clarification may also change fields on the context itself.
        other = copy(self)
        other.context = replace(self.context)
        return other

    def resolve(self, c, frame):
        keys = list(frame)
        for i, x in enumerate(frame[2:], 2):
            if isinstance(x, str) and x.startswith("@back:"):
                matches = [v for v in c.focus if self.agrees(x, v)]
                if len(matches) != 1:
                    if matches and frame[0] in VIEW:
                        c.question = Question.open((*keys[:i], None, *keys[i+1:]), matches)
                    return Reply("clarify", tuple(matches))
                keys[i] = matches[0]
        return tuple(keys)

    def query(self, c, frame, moment=NOW):
        scene = (c.scope.earlier, c.scene)[moment]
        c.scope = replace(c.scope, goal=frame, moment=moment)
        c.previous = frame
        if scene is None:
            return Reply("missing", frame=frame)
        mode, rel, *args = frame
        result = VIEW[mode](scene, self.scale, rel, *args)
        if self.fits and result.status == "answer" and not self.fits(frame, result.values):
            result = Reply("mismatch", by=result.by)
        if mode == "get" and len(result.values) > 1:
            return Reply("clarify", result.values)
        if mode == "all" and result.status == "answer":
            c.focus = result.values
        else:
            c.attend(args)
            # With only implicit roles in focus, keep concrete co-participants
            # from the same observation. Never fall back to an unrelated turn.
            if result.by and not any(not x.startswith("@") for x in c.focus):
                last = result.by[-1]
                c.focus = tuple(dict.fromkeys(x for (_, x), proof in scene.sources.items()
                                              if proof[-1] == last))
        return result._replace(frame=frame)

    def options(self, objects):
        for template in self.allowed:
            for choice in product(objects, repeat=template.count(None)):
                chosen = iter(choice)
                yield tuple(next(chosen) if x is None else x for x in template)

    def action(self, c, frame, source, refs=()):
        mode, *parts = frame
        event = tuple(parts)
        scene = c.scene
        c.previous = ()
        if mode == "deny":
            if any(event[:2] == fixed[:2] for fixed in self.profile):
                return Reply("locked", frame=frame)
            if len(scene.history) >= self.limit:
                return Reply("full")
            proof = scene.deny(event, refs, source)
            c.focus = (event[1],)
            return Reply("noted", by=proof, frame=frame)
        if mode != "fact":
            # A command referring to a group does not identify one member.
            # A count does: so many of its equal members, whichever they are.
            affected = [k for k in scene.units if kind(k[1]) != k[1] and k[1] in event[1:]]
            if affected:
                return Reply("ambiguous", by=scene.evidence(affected), frame=frame)
            groups = dict.fromkeys((r, kind(x)) for r, x in scene.facts if kind(x) in event[1:] and scene.grouped(r, kind(x)))
            if groups:
                split = self.split(scene, mode, frame, tuple(groups), source, refs)
                if split.status in COMPLETED:
                    c.focus = tuple(dict.fromkeys(x for _, x, _ in split.values))
                return split
        if mode == "plan":
            pool = self.options(parts[2:])
            plans = self.model.plans(scene.facts, event, pool)
            return Reply("plans" if plans else "blocked", plans, frame=frame)

        # A report can establish a fact even with an incidental role omitted.
        # An instruction always needs complete arguments and a valid precondition.
        if "?" in parts:
            c.pending = frame
            if mode != "seen":
                return Reply("ask", frame=frame)
        lost = ()
        status = "done" if mode == "do" else "noted"
        if mode == "fact":
            writes, reads = (event,), ()
        else:
            p = self.model.predict(scene.facts, event, check=mode == "do")
            if c.pending and (p.status != "ok" or any("?" in w for w in p.writes)):
                return Reply("ask", frame=frame)
            if p.status == "missing" and mode == "seen" and p.invalidates:
                status, lost = "partial", p.invalidates
            elif p.status != "ok":
                return Reply(p.status, p.missing, scene.evidence(p.reads), frame)
            writes, reads = p.writes, p.reads
        for fixed in self.profile:
            if fixed[:2] in lost or any(w[:2] == fixed[:2] for w in writes):
                return Reply("locked", frame=frame)
        if len(scene.history) >= self.limit:
            return Reply("full")
        quantity = mode == "fact" and source and getattr(source[-1], "quantity", ())
        size = quantity[1] if quantity else 1
        elsewhere = quantity and any(scene.facts[event[0], x] != event[2] and scene.units.get((event[0], x), 1) != size
                                     for x in scene.members(*event[:2]))
        if mode == "fact" and len(event) == 3 and (elsewhere or scene.grouped(*event[:2])):
            proof = scene.observe(event, size, refs, source)
        else:
            proof = scene.record(event, writes, (*reads, *refs), lost, source, size=size)
        c.focus = tuple(dict.fromkeys(x for _, x, _ in writes))
        return Reply("ask" if c.pending else status, writes, proof, frame)

    def split(self, scene, mode, frame, groups, source, refs):
        """An event over so many members of one counted group. The learned rule of the event is the same."""
        event = frame[1:]
        unclear = Reply("ambiguous", by=scene.evidence([(r, x) for r, k in groups for x in scene.members(r, k)]), frame=frame)
        counts = dict(getattr(source[-1], "counts", ())) if source else {}
        if len(groups) != 1 or mode == "plan" or "?" in event or counts.get(groups[0][1]) is None:
            return unclear
        (relation, thing), = groups
        count, fits, refusals = counts[thing], [], []
        others = {k: v for k, v in scene.facts.items() if k[0] != relation or kind(k[1]) != thing}
        for x in scene.members(relation, thing):
            p = self.model.predict({**others, (relation, thing): scene.facts[relation, x]}, event, check=mode == "do")
            if p.status != "ok":
                refusals.append(p)
            elif len(p.writes) != 1 or p.writes[0][:2] != (relation, thing):
                return unclear
            elif p.writes[0][2] != scene.facts[relation, x]:
                size = scene.units.get((relation, x), 1)
                if size is None or size >= count:
                    fits.append((x, p))
        if not fits and refusals and len(refusals) == len(scene.members(relation, thing)):
            p = refusals[0]
            return Reply(p.status, p.missing, scene.evidence(p.reads), frame)
        if len(fits) != 1:
            return unclear
        if len(scene.history) >= self.limit:
            return Reply("full")
        (x, p), = fits
        reads = tuple(k for k in p.reads if k != (relation, thing))
        proof = scene.part(event, relation, x, p.writes[0][2], count, (*reads, *refs), source)
        return Reply("done" if mode == "do" else "noted", p.writes, proof, frame)

    def accepts(self, c, pending, reply):
        if not pending or pending[0] not in ("fact", "seen") or pending.count("?") != 1:
            return False
        if reply[1] in ("-", pending[1]):
            return True
        if pending[0] == "seen":
            effect = self.model.predict(c.scene.facts, pending[1:], check=False)
            return any(rel == reply[1] and "?" in (x, v) for rel, x, v in effect.writes)
        return False

    def apply(self, c, frame, source, moment):
        question, c.question = c.question, None
        resolved = self.resolve(c, frame)
        if isinstance(resolved, Reply):
            return resolved
        frame = resolved
        pending, c.pending = c.pending, ()
        prompt, c.prompt = c.prompt, ()
        source = (source,) if source is not None else ()
        if frame[0] == "fill":
            if question and not question.resolved:
                selected = question.fill(frame[2])
                if not selected:
                    return Reply("unread")
                frame, moment = selected, c.scope.moment
            elif self.accepts(c, pending, frame):
                frame = tuple(frame[2] if x == "?" else x for x in pending)
            else:
                return Reply("unread")
            source = prompt + source
        if frame[0] == "again":
            if not c.previous:
                return Reply("clarify")
            moment = c.scope.moment
            kept = c.previous[2:]
            if sum(x not in ("?", "_") for x in kept) != 1:
                return Reply("clarify")
            frame = c.previous[:2] + tuple(x if x in ("?", "_") else frame[2] for x in kept)
        mode = frame[0]
        refs = tuple(k for item in source for k in getattr(item, "reads", ()))
        if c.alias:
            label, target, relation = c.alias
            if frame[1] != relation and label in frame[2:]:
                frame = (*frame[:2], *(target if x == label else x for x in frame[2:]))
                refs += ((relation, target),)
        if mode == "seek":
            result = self.query(c, ("get", *frame[1:]))
            if result.status == "missing":
                c.pending = ("fact", *frame[1:])
                return Reply("ask", frame=c.pending)
            return result
        if mode in VIEW:
            result = self.query(c, frame, moment)
            return result._replace(by=tuple(sorted(set(result.by) | set(c.scene.evidence(refs)))))
        if mode in ("fact", "deny", "seen", "do", "plan"):
            return self.action(c, frame, source, refs)
        if mode == "why":
            events = tuple(c.scene.history[i].event for i in c.evidence)
            return Reply("proof" if events else "missing", events, c.evidence, frame)
        if mode == "open" and not c.parent:
            if any(subject in frame[2:] for _, subject, _ in self.profile):
                return Reply("locked", frame=frame)
            c.parent = c.copy()
            c.alias = (frame[3], frame[2], frame[1])
            return self.action(c, ("fact", *frame[1:]), source)
        if mode == "close" and c.parent:
            c.scene, c.focus = c.parent.scene.copy(), c.parent.focus
            c.parent, c.alias, c.previous = None, (), ()
            return Reply("closed", frame=frame)
        return Reply("unread")

    def reject(self, result=None):
        # An interruption ends implicit reference. It is not a scene change.
        self.context.scope = Scope(earlier=self.context.scope.earlier)
        self.context.question = None
        self.context.preview = None
        self.context.prompt = self.context.pending = self.context.previous = ()
        self.context.evidence = ()
        return result or Reply("unread")

    def distinguish(self, frames, source, alternatives=(), *, moment=NOW):
        """One reply can select one differing role. Never resume a command."""
        scope = self.context.scope
        self.reject()
        question = Question.between(frames)
        if question:
            alternatives = question.live
            if question.goal[0] in VIEW or question.goal[0] in ("fact", "seen"):
                self.context.scope = replace(scope, goal=question.goal, moment=moment)
                self.context.question = question
                self.context.prompt = (source,)
        return Reply("clarify" if alternatives else "ambiguous", alternatives,
                     frame=frames[0] if frames else ())

    def resume(self, hint, view):
        """Only queries admit partial descriptions. Writes still need an exact fill."""
        active = self.context.question
        if not active or active.goal[0] not in VIEW:
            return None
        question = active.refine(hint, view.describe)
        if not question:
            return None
        if not question.resolved:
            self.context.question = question
            return Reply("clarify", question.live)
        key, = question.live
        frame = question.fill(key)
        result = self.play([frame], [view.reference(key, question.used)], moment=self.context.scope.moment)
        if self.context.previous:  # a committed query, including a missing answer
            self.context.question = question
        return result

    def play(self, frames, sources=None, *, moment=NOW):
        """Apply the turn privately. No successful prefix survives a failure."""
        if not frames:
            return self.reject()
        if len(frames) == 1 and frames[0][0] == "why" and self.context.preview:
            # An explanation of an open question keeps the factual slot alive.
            return Reply("proof", by=self.context.evidence, frame=frames[0])
        c = self.context.copy()
        c.preview = None
        actions, support = [], set()
        if sources is None:
            sources = [None] * len(frames)
        for frame, source in zip(frames, sources, strict=True):
            result = self.apply(c, frame, source, moment)
            if result.status == "closed":
                actions.clear()
                support.clear()
            elif result.status == "done":
                actions.append(result.frame[1:])
                support.update(result.by)
            elif result.status not in COMPLETED:
                if len(frames) > 1:
                    return self.reject(Reply("rollback"))
                if result.status == "clarify" and c.question:
                    c.scope = replace(c.scope, goal=c.question.goal, moment=moment)
                    c.pending = c.previous = c.prompt = ()
                elif result.status == "blocked" and len(result.values) == 1:
                    rel, x = result.values[0]
                    c.pending = ("fact", rel, x, "?")
                    result = Reply("ask", frame=c.pending)
                elif result.status not in ("ask", "blocked", "missing", "outside", "mismatch"):
                    return self.reject(result)
            if c.pending and source is not None:
                c.prompt = (source,)
            c.evidence = result.by
        c.scope = c.scope.advance(self.context, c)
        self.context = c
        if actions and result.status == "done":
            c.evidence = tuple(sorted(support))
            result = result._replace(values=tuple(actions), by=c.evidence)
        return result
