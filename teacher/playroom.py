"""A bounded text game in the same conversation hub. No disk-backed user memory."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "kb"), str(ROOT / "teacher"), str(ROOT)]

import introduce
import pour
import session
import turn
from reading import LOCAL_TALK, Reader, talk_weights, utter
from ability import preview
from alignment import Alignment
from contextual import Follow, NOW
from dispatch import Attempt
from dynamics import Dynamics, Example
from episode import Reply, Scale, kind
import stories
from game import Game, VIEW
from grounding import Grounding, Ambiguity, Note
from reference import Reference
from reflect import Questions
from units import Learner
from lang.uk import inquiry, voice
from lang.uk.play import Ukrainian, RELATIONS
from lang.uk.scope import plural, single
from lang.uk.voice import Voice

LESSONS = ROOT / "teacher" / "lessons"
REFERENCE = tuple(LESSONS / name for name in (
    "objects.jsonl", "objects-uk.jsonl", "object-evidence.jsonl", "object-senses.jsonl", "object-taxa.jsonl",
    "object-handbook.jsonl", "object-language.jsonl",
))
CASES = ROOT / "results" / "play-cases.json"
MAX_TURNS = 256
MAX_BYTES = 1024
REJECTED = frozenset({"ambiguous", "unread", "rollback", "locked"})


def mechanics(amounts=None):
    def demos(name):
        with (LESSONS / name).open(encoding="utf-8") as f:
            for line in f:
                yield Example.of(*json.loads(line))
    model = Dynamics(demos("motions.jsonl"), changes=Dynamics(demos("changes.jsonl")))
    if amounts is None:
        amounts = json.loads((LESSONS / "amounts.json").read_text(encoding="utf-8"))
    scale = Scale(Learner(3, amounts["samples"]), amounts["smaller"])
    return model, scale


def speech(paths, stage, encode, *, reorder=False, transfer=True):
    rows = [(origin, row) for origin, row in pour.practice(paths) if row["stage"] == stage]
    if not rows:
        raise ValueError(f"no demonstrations for {stage}")
    inputs = [row["question"] for _, row in rows]
    lessons = [(encode(row["question"]), tuple(row["key"].split())) for _, row in rows]
    return Alignment(lessons, reorder=reorder, transfer=transfer), inputs, [o for o, _ in rows]


def restrictions(parser):
    """A varying nominal in a count question can restrict the open role.

    Exact forms keep their original, unrestricted reading. Retain the source
    lesson when trying the more specific reading on a new noun.
    """
    for i, (words, frame) in enumerate(parser.lessons):
        if frame[0] == "count" and frame[2] == "?":
            for word in words:
                for key, tag, _ in word:
                    if tag[0] == "NOUN" and key not in frame and parser.alternatives.get((frame[1], key)):
                        yield i, (words, (*frame[:2], key, *frame[3:]))


class Course:
    def __init__(self, *, paths=None, talk=LOCAL_TALK, demonstrations=None, reader=None,
                 reference=REFERENCE, amounts=LESSONS / "amounts.json"):
        self.weights = talk_weights(talk)
        self.uk = Ukrainian(reader=reader or Reader(), weights=json.loads(CASES.read_text(encoding="utf-8"))["weights"])
        quantities = json.loads(amounts.read_text(encoding="utf-8"))
        self.rules, self.scale = mechanics(quantities)
        names = quantities["names"]
        if any(not isinstance(names.get(label), str) or not names[label].strip()
               for _, label in self.scale.observer.lessons):
            raise ValueError("missing spoken form for a demonstrated quantity")
        self.parser, examples, self.origins = speech(paths or [LESSONS / "uk.jsonl"], "play:uk",
                                                    self.uk.encode, reorder=True)
        self.voice = Voice(self.uk, self.parser, examples, names)
        limited = dict(restrictions(self.parser))
        self.sources = tuple(limited)
        self.limited = Alignment(limited.values(), reorder=True)
        self.allowed = tuple(dict.fromkeys(
            tuple(v if i == 0 or v.startswith("@") else None for i, v in enumerate(frame[1:]))
            for _, frame in self.parser.lessons if frame[0] == "do"))
        self.follow = self.stories = None
        self.intro = introduce.Introduction(self.uk.reader, self.weights, "game",
                                            grammar=self.uk.weights)
        self.reference = (Reference(reference, self.uk.terms, "objects:uk", self.uk.questions(self.intro.examples))
                          if reference else None)
        self.intro.questions = Questions(self.uk, self.parser, self.intro)
        aloud = {**names, **quantities.get("aloud", {})}
        # The lessons show which amount is smaller. The smallest one is no amount to say.
        less = [b for _, b in self.scale.order]
        self.intro.questions.row = tuple(aloud[label] for label in sorted(set(less), key=less.count))
        if demonstrations is None:
            # A custom set of alignment lessons need not contain the base
            # questions used to ground the bundled follow-up demonstrations.
            demonstrations = () if paths else json.loads((LESSONS / "follow.json").read_text(encoding="utf-8"))
        self.follow = Follow(self.parser, VIEW, self.demonstrate(demonstrations))
        self.stories = stories.Stories(self, stories.load(LESSONS / "stories.json")) if not paths or LESSONS / "uk.jsonl" in paths else None
        self.intro.verify(lambda: PlaySession(self))

    def demonstrate(self, episodes):
        """Use the original reader and a fresh game for each observed transition."""
        for row in episodes:
            game = self.game()
            for text in row["setup"]:
                if self.play(game, text).status != "noted":
                    raise ValueError("could not ground demonstration")
            match, = self.parser.read(self.uk.encode(row["question"]))
            before = self.play(game, row["question"])
            change = self.play(game, row["change"])
            if (before.status not in ("answer", "empty") or match.frame[0] not in VIEW
                    or change.status not in ("done", "noted") or change.incomplete):
                raise ValueError("unresolved question or change in demonstration")
            scope = game.context.scope
            after = game.play([before.frame])
            if after.status not in ("answer", "empty"):
                raise ValueError("unobservable result in demonstration")
            for text, expected in row["observations"]:
                yield (match.lesson, self.uk.encode(text), before.frame, scope.sides,
                       (before.values, after.values), tuple(expected))

    def game(self):
        profile = (("name", "@self", self.intro.profile.one("name").lower()),)
        return Game(self.rules, self.scale, profile, self.allowed, self.uk.agrees,
                    fits=self.voice.fits)

    def bind(self, view, text, match, phrases):
        frame, reads = view.refer(match.frame)
        labels = view.labels(frame, (*self.uk.reader.spoken(text), *phrases))
        amount = plural(self.uk.reader, frame[2], labels) if frame[0] == "fact" else ()
        counts = (tuple((x, 1) for x in dict.fromkeys(frame[2:]) if single(self.uk.reader, x, labels))
                  if frame[0] in ("seen", "do") else ())
        return frame, Note(text, match.lesson, labels, reads, amount, counts)

    def counted(self, view, text, parts):
        """An event over so many things is the same event over the thing, with the number kept beside it."""
        if len(parts) != 1 or parts[0].sign < 0 or not parts[0].units:
            return None
        part, = parts
        choices = self.parser.read(self.uk.encode(part.text))
        if len(choices) != 1 or choices[0].frame[0] not in ("seen", "do"):
            return None
        roles = [i for i, x in enumerate(choices[0].frame) if i > 1 and x in part.names]
        if len(roles) != 1:
            return None
        frame, note = self.bind(view, part.text, choices[0], [])
        thing = frame[roles[0]]
        others = tuple((x, n) for x, n in note.counts if x != thing)
        return (frame,), note._replace(said=text, counts=(*others, (thing, part.units)))

    def confirms(self, text, reading):
        """Deny a predicate with a verb only if the lessons independently
        recognize a static fact with the same roles, not a change of state."""
        choices = self.parser.read(self.uk.encode(text, mentions=[]))
        if len(choices) != 1:
            return False
        f = choices[0].frame
        value = reading["value"].get("thing", {})
        return (f[:2] == ("fact", RELATIONS.get(reading["concept"]))
                and f[2] in reading["subject"].get("names", ()) and f[3] in value.get("names", ()))

    def read(self, text):
        return self.uk.reader.read(text, confirmed=self.confirms)

    def interpret(self, view, part, options=(), assertion=None):
        words = self.uk.encode(part)
        choices = self.parser.read(words)
        phrases = []
        if not choices or options:
            grouped = self.uk.encode(part, mentions=phrases)
            if len(grouped) < len(words):
                more = self.parser.read(grouped)
                replies = [m for m in more if m.frame[0] == "fill" and m.frame[2] in options]
                if replies or not choices:
                    words, choices = grouped, replies or more
        if not choices:
            choices = tuple(m._replace(lesson=self.sources[m.lesson]) for m in self.limited.read(words))
        if len(choices) > 1:
            raise Ambiguity(frames=tuple(m.frame for m in choices))
        if choices:
            frame, note = self.bind(view, part, choices[0], phrases)
            return (frame,), note
        options = (list(self.uk.reader.assertions(assertion)) if assertion
                   else self.uk.reader.clause(part))
        effects = {r for f in self.parser.embedded(words, ("seen", "do"))
                   for r in self.rules.fields(f[1:])} if options else set()
        parsed, labels = view.interpret(options, effects)
        if not parsed:
            view.mention(self.uk.reader.spoken(part))
        return parsed, Note(part, None, labels)

    def assertions(self, view, text, parts):
        """All members must ground the same complete, static predicate."""
        frames, notes = [], []
        for part in parts:
            batch, note = self.interpret(view, part.text, assertion=part)
            if len(batch) != 1:
                return (), ()
            f, = batch
            if (f[0] not in ("fact", "deny") or "?" in f or not part.accepts(f[2])
                    or frames and (f[1], f[3:]) != (frames[0][1], frames[0][3:])):
                return (), ()
            frames.append(("deny" if part.sign < 0 else "fact", *f[1:]))
            quantity = (f[2], part.units, part.phrase) if part.units else note.quantity
            notes.append(note._replace(said=text, quantity=quantity))
        return frames, notes

    def view(self, game):
        return Grounding(game.context, self.weights, RELATIONS, "name", "at")

    def play(self, game, text, modes=None):
        return self.attempt(game, text, modes).reply

    def assess(self, game, text, kind, task):
        view = self.view(game)
        try:
            if kind == "retry":
                frame, source = task
                note = source or Note(text, None)
            elif kind == "query":
                batch, note = self.interpret(view, task)
                if len(batch) != 1 or batch[0][0] not in VIEW:
                    return None
                frame, = batch
                # The ordinary clause reader can return a useful partial
                # reading. A self-assessment must cover every named argument.
                if note.example is None and any(view.key(m) not in frame[2:]
                                                for m in self.uk.reader.spoken(task)):
                    return Attempt(game.reject())
                note = note._replace(said=text)
            else:
                matches, phrases = task
                if len(matches) != 1:
                    raise Ambiguity(frames=tuple(m.frame for m in matches))
                frame, note = self.bind(view, text, matches[0], phrases)
            result = preview(game, frame, note, self.parser)
            frames = (frame,)
        except Ambiguity as exc:
            frames = exc.frames
            result = game.distinguish(frames, Note(text, None), exc.values)
        return Attempt(result, tuple(("probe", *f[1:]) for f in frames), True)

    def attempt(self, game, text, modes=None):
        if self.stories and (modes is None or "count" in modes) and self.stories.first(text):
            told = self.stories.tell(game, text)
            if told:
                return told
        before = game.context
        result = self.understand(game, text, modes)
        if self.stories and modes is None and (
                result.reply.status == "noted" and not result.aligned and self.stories.counts(text)
                or self.stories.mistaken(text, result)):
            after, game.context = game.context, before
            told = self.stories.tell(game, text)
            if told:
                return told
            game.context = after
        if (self.stories and (modes is None or "count" in modes)
                and (result.reply.status in ("unread", "ambiguous", "missing", "rollback") or result.reply.incomplete)):
            told = self.stories.tell(game, text)
            if told and (modes is None or all(f[0] in modes for f in told.frames)):
                return told
        if modes is None and result.reply.status in ("unread", "ambiguous"):
            return self.doubt(game, text) or result
        return result

    def doubt(self, game, text):
        """Something was done to a counted thing, and what it was is not clear. The old number is not claimed any more."""
        tokens = [t for t in utter.words(text) if t[0].isalpha()]
        if "?" in text or any(t.lower() in self.uk.reader.g["deny"] for t in tokens):
            return None
        words = self.uk.encode(text)
        if not any(tag[:2] == ("VERB", "past") for word in words for _, tag, _ in word):
            return None
        scene = game.context.scene
        named = {k for word in words for k, tag, _ in word if tag[0] == "NOUN"}
        if self.stories:
            spoken = {k for i, t in enumerate(tokens) for k, pos, _, _ in self.uk.reader.word(t, i == 0) if pos == "NOUN"}
            named |= {k for k, names in self.stories.called(scene).items() if names & spoken}
        groups = [(r, x) for r, x in scene.facts if kind(x) in named and scene.grouped(r, kind(x))]
        things = tuple(dict.fromkeys(kind(x) for _, x in groups))
        if len(things) != 1:
            return None
        game.context = game.context.copy()
        game.context.scene.doubt(things[0])
        game.context.focus = things
        return Attempt(Reply("unsure", things, scene.evidence(groups)), (("seen", "-", *things),), True)

    def understand(self, game, text, modes=None):
        # Keep the intended operation even when execution requests a missing fact.
        if modes is None or "get" in modes:
            q = self.intro.questions.in_context(text, game.context)
            if q and q[0] in {"scene", "query", "retry"}:
                check = self.assess(game, text, *q)
                if check:
                    return check
        view = self.view(game)
        question = game.context.question
        if question and (modes is None or question.goal[0] in modes):
            result = game.resume(self.uk.reader.fragment(text), view)
            if result:
                return Attempt(result, (question.goal,), True)
        options = question.live if question and not question.resolved else ()
        frames, notes = [], []
        incomplete, missed = False, []
        parts = tuple(self.uk.reader.sentences(text))
        moment = NOW
        try:
            for part in parts:
                part = part.strip()
                members = self.uk.reader.observations(part)
                if members is not None:
                    event = self.counted(view, part, members)
                    batch, sources = (event[0], [event[1]]) if event else self.assertions(view, part, members)
                    if not batch:
                        incomplete, missed = True, [*missed, part]
                    frames.extend(batch)
                    notes.extend(sources)
                    continue
                batch, note = self.interpret(view, part, options)
                if not batch:
                    incomplete, missed = True, [*missed, part]
                frames.extend(batch)
                notes.extend([note] * len(batch))
            # A shorter reading can recover a single query. It must never
            # make a partly understood command executable.
            reading = None
            if (self.follow and len(parts) == 1 and (modes is None or not VIEW.keys().isdisjoint(modes))
                    and all(f[0] in VIEW or f[0] == "again" for f in frames)):
                words = self.uk.encode(text, mentions=[], detached=self.follow.marked)
                reading = self.follow.read(words, game.context.scope, frames)
            if reading is not None:
                choices, moment = reading
                if not choices:
                    return Attempt(game.reject(Reply("ambiguous" if moment is None else "clarify")))
                if len(choices) > 1:
                    raise Ambiguity(frames=choices)
                frame, reads = view.refer(choices[0])
                frames, notes, incomplete = [frame], [Note(text, None, reads=reads)], False
        except Ambiguity as exc:
            if modes is not None and any(f[0] not in modes for f in exc.frames):
                return Attempt(game.reject())
            if len(parts) != 1:
                return Attempt(game.reject(Reply("rollback")), tuple(frames))
            reply = game.distinguish(exc.frames, Note(text, None), exc.values, moment=moment)
            return Attempt(reply, exc.frames)
        if modes is not None and any(f[0] not in modes for f in frames):
            return Attempt(game.reject())
        if incomplete and any(f[0] not in VIEW and f[0] not in ("fact", "deny", "seen", "again") for f in frames):
            return Attempt(game.reject(Reply("rollback")), tuple(frames))
        waiting = game.context.preview
        reply = game.play(frames, notes, moment=moment)._replace(incomplete=incomplete and bool(frames),
                                                                      unheard=tuple(missed) if frames else ())
        if waiting and len(frames) == 1 and waiting.answered(reply):
            reply = preview(game, waiting.goal, waiting.source, self.parser)
        aligned = reading is not None or bool(notes) and all(n.example is not None for n in notes)
        return Attempt(reply, tuple(frames), aligned, notes[-1].example if notes else None)


class PlaySession:
    """Only the text of this game can be replayed, never a supplied state or action."""
    def __init__(self, course):
        self.course = course
        self.game = course.game()
        self.turns = []
        self.b = 0
        self.topic = None
        self.receipt = None

    @property
    def own(self):
        return self

    def fresh(self):
        return PlaySession(self.course)

    def state(self):
        return self.turns.copy()

    def restore(self, state):
        if type(state) is not list or len(state) > MAX_TURNS:
            raise ValueError("invalid play history")
        trial = self.fresh()
        for text in state:
            if type(text) is not str or len(text.encode()) > MAX_BYTES:
                raise ValueError("invalid play turn")
            trial.hear(text)
        self.game, self.turns, self.b, self.topic = trial.game, trial.turns, trial.b, trial.topic
        self.receipt = trial.receipt
        return self

    def holds(self, thing, concept):
        return self.game.context.scene.facts.get((concept, thing))

    def ask(self, text):
        return self.hear(text, set(VIEW) | {"again", "why"})

    def tell(self, text):
        return self.hear(text, {"fact", "deny", "seen", "fill"})

    def consult(self, text, modes):
        """Read-only questions about a named subject, outside a hypothetical world."""
        previous, self.receipt = self.receipt, None
        if (not self.course.reference or self.game.context.parent is not None
                or modes is not None and "get" not in modes or len(text.encode()) > MAX_BYTES):
            return None
        proof = previous is not None and inquiry.asks_why(text)
        reading = previous if proof else self.course.reference.read(text)
        if reading is None:
            return None
        return self.report(reading, proof)

    def report(self, reading, proof=False, *, remember=True):
        if remember:
            self.receipt = reading
        # The same surface term may have a local description. Keep it out
        # of both the public answer key and the public proof.
        local = {}
        scene = self.game.context.scene
        slot = reading.concept, reading.term
        if slot in scene.facts:
            local = {"value": scene.facts[slot], "by": scene.sources[slot]}
        return {"from": "reference", "status": "proof" if proof and reading.evidence else reading.status,
                "subject": reading.subject, "concept": reading.concept, "lessons": reading.lessons,
                **({"proposed": reading.proposed} if reading.proposed else {}),
                **({"refuted": True, "exclusion": self.course.reference.distinction(reading)}
                   if reading.counter else {}),
                "key": voice.NO if reading.counter else ", ".join(reading.values), "values": reading.values,
                "text": voice.reference(reading, proof, local.get("value")),
                **({"scene": local} if local else {}),
                "basis": reading.basis, "by": tuple(c.id for c in reading.evidence),
                "evidence": [c.report() for c in reading.evidence],
                "alternatives": [c.report() for c in reading.alternatives]}

    @turn.scoped
    def hear(self, text, modes=None):
        example = None
        if len(self.turns) >= MAX_TURNS or len(text.encode()) > MAX_BYTES:
            result = Reply("full")
        else:
            previous, self.topic = self.topic, None
            reply = self.consult(text, modes)
            if not reply and (modes is None or "get" in modes):
                spoken = introduce.uk.complete_name(self.course.uk.reader, text) if previous == "welcome" else text
                reply = self.course.intro.answer(spoken, previous, after_name=previous == "speaker",
                                                  context=self.game.context)
            if reply:
                self.game.reject()
                self.topic = previous if reply.get("topic") == "evidence" else reply.get("topic")
                if reply.get("topic") == "welcome":
                    self.game.play([("seek", "name", "@player", "?")])
                    reply["status"] = "ask"
                self.turns.append(text)
                self.b += len(text.encode()) + 1
                return reply
            attempt = self.course.attempt(self.game, text, modes)
            result, example = attempt.reply, attempt.example
            if result.frame[1:3] == ("name", "@player") and result.status in ("answer", "noted"):
                self.topic = "speaker"
            saved = "" if result.status in REJECTED else text
            self.turns.append(saved)
            self.b += len(saved.encode()) + 1
        return self.render(result, example)

    def render(self, result, example=None):
        scene = self.game.context.scene
        check = self.game.context.preview
        if check and (result == check.result or result.status == "proof"):
            words = self.course.voice.assessment(check, scene, result.status == "proof")
        else:
            check = None
            words = self.course.voice.render(result, scene, example)
        question = self.game.context.question
        if result.status == "clarify" and question and question.goal[0] in VIEW:
            if len(question.live) > 2:
                pair = self.course.uk.reader.contrast(question, self.course.view(self.game).things)
                if pair:
                    words = utter.contrast(pair)
            words = utter.clarification(question.issue) + words
        if result.incomplete:
            words += voice.partly(result.unheard)
        evidence = []
        for i in result.by:
            step = scene.history[i]
            labels = [self.course.origins[n.example][0] for n in step.source or ()
                      if n.example is not None]
            evidence.append({"id": i, "event": step.event, "depends": step.by[:-1],
                             "from": "game" if step.source else "profile", "lessons": labels})
        observed = {"goal": check.goal, "result": check.result.status} if check else None
        return {"from": "play", "status": result.status, "values": result.values,
                **({"observed": observed} if observed else {}),
                "by": result.by, "incomplete": result.incomplete, "unheard": result.unheard, "text": words, "evidence": evidence}


def hub(*, reference=REFERENCE):
    return session.Hub(lambda: Course(reference=reference), PlaySession)
