"""What has been demonstrated, and what is possible in a particular scene."""
from typing import NamedTuple

from contextual import NOW
from episode import Reply


class Check(NamedTuple):
    level: int
    expected: str
    observed: str | None


def verified(checks):
    """All witnesses at a level must agree. Never jump over an untested step."""
    levels = {}
    for level, expected, observed in checks:
        levels[level] = levels.get(level, True) and observed is not None and expected == observed
    bound = 0
    if levels.get(0, True):
        while levels.get(bound + 1):
            bound += 1
    return bound


class Preview(NamedTuple):
    goal: tuple
    result: Reply
    source: object

    def answered(self, reply):
        """Only an observation of the requested value can reopen the test."""
        return (self.result.status == "ask" and reply.status == "noted" and not reply.incomplete
                and any(row[:2] == self.result.frame[1:3] for row in reply.values))


def question(alignment, gap):
    """Use the same demonstrated reading as the question we can actually ask."""
    choice = min(alignment.forms(("get", "root"), gap[1:]), key=lambda p: p[0], default=None)
    if choice:
        return (choice[1].frame[0], *gap[1:])


def unanswered(context, alignment):
    """Recover an open trial or a missing value, never an earlier instruction."""
    gap = context.pending
    if gap and gap[0] == "fact" and gap[-1] == "?":
        if context.preview:
            return context.preview.goal, context.preview.source
        goal = question(alignment, gap)
        if goal:
            return goal, next(iter(context.prompt), None)
    goal = context.previous
    if (context.scope.moment == NOW and goal and goal[0] in {"get", "root"} and goal[-1] == "?"
            and context.scene.project(goal[1], goal[2:]).status == "missing"):
        return goal, None


def gaps(goal, result):
    """Only missing values of functional relations admit a factual answer."""
    mode, relation, *args = goal
    if result.status == "ask":
        yield result.frame
    elif mode == "do" and result.status in {"missing", "blocked"}:
        for rel, x in result.values:
            yield "fact", rel, x, "?"
    elif mode in {"get", "root"} and result.status == "missing" and args[-1] == "?":
        yield "fact", relation, *args


def preview(game, frame, source, alignment):
    """A trial can supply an answer or a question, never a write or an instruction."""
    trial = game.fork()
    resolved = trial.resolve(trial.context, frame)
    if isinstance(resolved, Reply):
        return game.reject(resolved)
    frame = resolved
    result = trial.play([frame], [source])
    scene = game.context.scene
    prior = tuple(i for i in result.by if i < len(scene.history))
    result = result._replace(by=prior)
    if result.status == "done":
        result = result._replace(status="ready")
    elif result.status == "blocked" and not result.values:
        plan = trial.play([("plan", *result.frame[1:])])
        if plan.status == "plans":
            # The planner proposes paths from learned effects. Verify each
            # sequence under the same locks and limits as a real transaction.
            paths, support = [], set(prior)
            for path in plan.values:
                run = game.fork().play([("do", *step) for step in path])
                if run.status == "done":
                    paths.append(path)
                    support.update(i for i in run.by if i < len(scene.history))
            if paths:
                result = plan._replace(values=tuple(paths), by=tuple(sorted(support)))

    game.reject()
    c = game.context
    # Mentioning a participant shifts reference even when no action occurs.
    # A command's hypothetical effects cannot introduce another referent.
    if frame[0] == "do":
        c.attend(frame[3:])  # exclude the implicit actor
    else:
        c.focus = trial.context.focus
    for gap in gaps(frame, result):
        if gap[0] == "fact" and gap.count("?") == 1 and question(alignment, gap):
            c.pending, c.prompt = gap, (source,)
            result = Reply("ask", by=prior, frame=gap)
            break
    if result.status == "ask" and not c.pending:
        result = Reply("missing", by=prior, frame=frame)
    c.evidence = result.by
    c.preview = Preview(frame, result, source)
    return result
