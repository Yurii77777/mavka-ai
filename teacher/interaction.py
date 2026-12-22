"""Conversation and game propose turns without borrowing each other's facts."""
from copy import copy
from typing import NamedTuple

from dispatch import Attempt, Bid, Dialogue, connected, dialogue
from episode import Reply
from game import VIEW
from lang.uk import inquiry
from playroom import MAX_BYTES, MAX_TURNS, PlaySession, REJECTED
from talk import Talk


class Offer(NamedTuple):
    stage: "Stage"
    attempt: Attempt
    bid: Bid | None

    def commit(self, before):
        if len(self.stage.turns) > MAX_TURNS:
            return before, before.render(Reply("full"))
        return self.stage, self.stage.render(self.attempt.reply, self.attempt.example)


def valid_text(text):
    return type(text) is str and len(text.encode()) <= MAX_BYTES


class Stage(PlaySession):
    """An independent scene with no access to a speaker or a store."""
    opened = None

    @property
    def current(self):
        return bool(self.turns) and self.turns[-1] is not None

    @property
    def imagined(self):
        return self.game.context.parent is not None

    def pause(self, marker=None):
        # None is another topic. An empty turn stays in this scene but
        # cannot leave evidence, pending instructions or implicit focus.
        if self.current:
            self.game.reject()
            self.game.context.focus = ()
            self.turns.append(marker)
            self.b += 1

    def run(self, text, modes=None):
        inside = self.imagined
        if self.current and inquiry.asks_why(text):
            frames = (("why", "-"),)
            a = Attempt(self.game.play(frames), frames, True)
        else:
            a = self.course.attempt(self.game, text, modes)
        # Only admitted text can be replayed. A rejected read-only request
        # must not become an executable command after a restore.
        if a.reply.status in REJECTED:
            self.pause("")
        else:
            if self.imagined != inside:
                # Only trim at an utterance boundary. A compound turn can
                # also contain changes to the enclosing scene.
                self.opened = len(self.turns) if self.imagined and a.frames[0][0] == "open" else None
            self.turns.append(text)
            self.b += len(text.encode()) + 1
        return a

    @classmethod
    def replay(cls, course, history):
        if type(history) is not list or len(history) > MAX_TURNS + 1:
            raise ValueError("invalid scene history")
        stage = cls(course)
        for text in history:
            if text in (None, "") and stage.current:
                stage.pause(text)
            elif valid_text(text) and len(stage.turns) < MAX_TURNS:
                if stage.run(text).reply.status in REJECTED:
                    raise ValueError("rejected scene turn")
            else:
                raise ValueError("invalid scene turn")
        return stage

    def fork(self):
        after = copy(self)
        after.game = self.game.fork()
        after.turns = self.state()
        return after

    def decline(self):
        after = self.fork()
        after.pause("")
        return Offer(after, Attempt(Reply("unread")), None)

    def offer(self, text, modes=None, tentative=False):
        """The attempt sees its own context. Only a selected fork may survive."""
        if not valid_text(text):
            return None
        after = self.fork()
        a = after.run(text, modes)
        r = a.reply
        kinds = a.kinds
        if kinds == {"close"} and self.turns and not tentative and r.status == "unread":
            a = Attempt(Reply("closed"), a.frames, True)
            after = Stage(self.course)
        elif r.status == "closed" and self.opened is not None and kinds == {"close"}:
            after = Stage.replay(self.course, self.turns[:self.opened])
            after.pause()
        elif r.status == "closed" and (len(after.turns) > MAX_TURNS
                                       or not any(step.source for step in after.game.context.scene.history)):
            after = Stage(self.course)
        bid = None if self.imagined else a.assess(self.game.context, after.game.context,
                                                 current=self.current, tentative=tentative)
        return Offer(after, a, bid)


def evaluate(talk, clauses, profile, stage, text, modes, pending, independent=None):
    """Only literal, neutral observations can keep both interpretations open."""
    chat = dialogue(talk, clauses, bool(profile), started=bool(stage.turns), active=stage.current)
    stories = stage.course.stories
    # "Я з'їв одне" speaks of the speaker, but one of what: that is in the counted scene.
    left_out = bool(stories and stories.left_out(text))
    if chat is None:
        if not left_out:
            return None, ()
        chat = Dialogue(Bid(False, False, False, False, 0.), frozenset(), False)
    first = stage.offer(text, modes)
    if not first:
        return None, ()
    a = first.attempt
    neutral = modes is None and not stage.current and not profile and chat.literal and a.literal
    # A more general mention can refer to several described things.
    # Include the reader's noun keys, leaving disambiguation to the scene.
    roles = a.roles | chat.names
    space = len(stage.turns) + len(pending) < MAX_TURNS - 1
    draft = (*pending, (text, roles)) if neutral and space else ()

    # Recover a fresh scene from the connected neutral statements only.
    # Personal state, public answers and unrelated remarks have no input here.
    offers = [first]
    # One of several things was moved: how many are left needs the scene
    # where they were counted, even if the sentence can be read without it.
    event = a.reply.status == "noted" and a.kinds == {"seen"}
    # "Зайчик з'їв одну": one of what was counted in the last statement.
    left_out = left_out and bool(pending)
    if pending and not profile and (event or left_out or a.reply.status != "noted"):
        if left_out:
            roles = roles | pending[-1][1]
        if not roles or any(x.startswith("@back:") for x in roles):
            roles = roles | pending[-1][1]
        keep = connected([args for _, args in pending], roles)
        if keep:
            local = stage.fork()
            # New neighbours can turn even a literal description into a
            # choice. Do not reason from a partially reconstructed scene.
            for i in keep:
                prior = local.run(pending[i][0])
                if not prior.literal:
                    break
            else:
                scene = local.game.context.scene
                if not event and not left_out:
                    offers.append(local.offer(text, modes, tentative=True))
                elif left_out or any(scene.grouped(r, x) for r, x in scene.facts if x in roles):
                    told = local.offer(text, modes, tentative=True)
                    if told.bid:
                        offers.append(told._replace(bid=told.bid._replace(current=True)))
    valid = (o for o in offers if o.bid and o.bid > chat.bid)
    best = max(valid, key=lambda o: o.bid, default=None)
    if best and "probe" in best.attempt.kinds and not best.bid.grounded:
        check = best.stage.game.context.preview
        if check and check.goal[0] in VIEW and (chat.bid.feasible or any(
                m.get("proper") and best.attempt.roles.intersection(m.get("names", ()))
                for c in clauses for m in c.get("spoken", ()))):
            return None, ()
    # An unresolved follow-up has no warrant for borrowing a public
    # namesake or a previous public subject. Ask only for an independent
    # reading, and keep the scene's abstention if none is supported.
    unresolved = (a.reply.status == "unread" and not chat.names
                  or a.reply.status == "missing" and a.aligned)
    if not best and not chat.bid.feasible and stage.current:
        if modes is None and not text.rstrip().endswith("?"):
            return stage.decline(), ()
        if unresolved and not a.reply.incomplete and independent and not independent(text):
            return first, ()
    return best, () if best else draft


def restore_context(stage, texts):
    """Validate each candidate in isolation. Do not consult a journal or personal facts."""
    if (stage.current or stage.imagined or type(texts) is not list
            or not 0 < len(texts) < MAX_TURNS - len(stage.turns)):
        raise ValueError("invalid conversation context")
    course = stage.course
    talk = Talk(None, w=course.weights)
    result = []
    for text in texts:
        if not valid_text(text):
            raise ValueError("invalid observation")
        clauses = course.read(text)
        _, draft = evaluate(talk, clauses, None, stage, text, None, ())
        if not draft:
            raise ValueError("not a neutral observation")
        result.extend(draft)
    return tuple(result)
