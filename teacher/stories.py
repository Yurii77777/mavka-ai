"""Stories about a counted group: some came, some went, how many are there now?

The lessons show a sentence with the number before and after it. From these
the learner takes what each verb does: a group is there, grows, shrinks or
stays the same. For verbs of motion it also takes what the prefix does, when
at least SHOWN verbs agree and none is against. Nothing else is guessed: with
an unknown verb the sentence stays unread, and Mavka asks how many there are.
"""
from collections import defaultdict
import json

from dispatch import Attempt
from episode import Reply, kind
from grounding import Note
from lang.uk import story

AT, HERE, SHOWN = "at", "@here", 3


class Stories:
    def __init__(self, course, lessons):
        self.course, self.uk = course, course.uk
        self.verbs, self.marks, self.words = {}, {}, set()
        prefixes = defaultdict(lambda: defaultdict(set))
        for text, before, after in lessons["changes"]:
            s = story.read(self.uk, text)
            if s is None or not s.verbs or not s.count:
                raise ValueError(f"a lesson of stories is not read: {text}")
            moved = None if before is None else after - before
            if moved is None and after != s.count or moved and abs(moved) != s.count:
                raise ValueError(f"the numbers of a lesson do not fit: {text}")
            does = "is" if moved is None else "more" if moved > 0 else "less" if moved else "same"
            for verb in s.verbs:
                if self.verbs.setdefault(verb, does) != does:
                    raise ValueError(f"lessons disagree about a verb: {text}")
                prefix = story.motion(verb)
                if prefix:
                    prefixes[prefix][does].add(verb)
            self.words |= s.marks
        self.prefixes = {p: next(iter(by)) for p, by in prefixes.items()
                         if len(by) == 1 and len(next(iter(by.values()))) >= SHOWN}
        for text, scope in lessons["questions"]:
            s = story.read(self.uk, text)
            if s is None:
                raise ValueError(f"a question of the lessons is not read: {text}")
            for mark in (*s.verbs, *s.marks):
                self.marks[mark] = scope

    def does(self, verbs):
        found = {self.verbs.get(v) or self.verbs.get(story.twin(v)) or self.prefixes.get(story.motion(v))
                 for v in verbs} - {None}
        return found.pop() if len(found) == 1 else None

    # What the words point at in the scene.
    def places(self, scene, thing=None):
        return tuple(dict.fromkeys(v for (r, x), v in scene.facts.items() if r == AT and thing in (None, kind(x))))

    def things(self, scene):
        """All things ever counted in the scene, the last one first."""
        said = [kind(e[1]) if e[0] == AT else e[-1] for e in (s.event for s in reversed(scene.history) if s.source)
                if e[0] == AT or e[0] == "story"]
        return tuple(dict.fromkeys(said))

    def thing(self, scene, part):
        known = self.things(scene)
        if part is None:
            return known[0] if known else None
        # A plural can come from several words of the dictionary: any common one is enough.
        called = self.called(scene)
        return next((k for name in part.names for k in known if name in called[k]), part.names[0])

    def called(self, scene):
        names = defaultdict(set)
        for step in scene.history:
            for note in step.source or ():
                for key, mention in note.mentions:
                    names[key].update(n.lower() for n in mention.get("names", ()))
        for key in self.things(scene):
            names[key].add(key)
        return names

    def place(self, scene, part, among):
        """A place by its name, or the one that a pronoun fits. None: nobody fits, or several do."""
        name = part.names[0]
        if name.startswith("@back:"):
            fits = [v for v in among if self.uk.agrees(name, v)]
            return fits[0] if len(fits) == 1 else None
        if name.startswith("@"):
            return name
        return next((v for n in part.names for v in among if v == n), name)

    def origin(self, scene, thing):
        return next((s.event[2] for s in scene.history if s.event[0] == AT and kind(s.event[1]) == thing), None)

    def member(self, scene, thing, place):
        return next((x for x in scene.members(AT, thing) if scene.facts[AT, x] == place), None)

    def grow(self, scene, event, thing, place, n, source):
        x = self.member(scene, thing, place)
        old = scene.units.get((AT, x), 1) if x else 0
        fresh = thing if not scene.members(AT, thing) else f"{thing}#{len(scene.history)}"
        key = x or fresh
        scene.record(event, ((AT, key, place),), ((AT, key),), (), source, size=None if old is None else old + n)

    def shrink(self, scene, event, x, n, target, source):
        size = scene.units.get((AT, x), 1)
        if size is not None and size < n:
            return False
        if target:
            scene.part(event, AT, x, target, n, (), source)
        elif size == n:
            scene.record(event, (), ((AT, x),), ((AT, x),), source)
        else:
            scene.record(event, ((AT, x, scene.facts[AT, x]),), ((AT, x),), (), source,
                         size=None if size is None else size - n)
        return True

    def happen(self, game, s, said, near=None):
        does = self.does(s.verbs)
        if does is None or not s.marks <= self.words or not s.count or len(s.places) > 1:
            return None
        if does != "is" and not s.past or does == "is" and s.denied:
            return None
        scene = game.context.scene
        if len(scene.history) >= game.limit:
            return None
        thing = self.thing(scene, s.thing)
        if thing is None or s.denied and thing not in self.things(scene):
            return None
        if s.denied:
            return Reply("noted", (), scene.evidence([(AT, x) for x in scene.members(AT, thing)]), ("seen", "-", thing))
        mention = s.thing.mention if s.thing else None
        note = Note(said, None, ((thing, mention),) if mention else ())
        source, event = (note,), ("story", "/".join(sorted(s.verbs)), thing)
        around, everywhere = self.places(scene, thing), self.places(scene)
        named = s.places[0] if s.places else None
        spot = self.place(scene, named, around + everywhere) if named else None
        to = self.place(scene, s.to, around + everywhere) if s.to else None
        if does == "is":
            holder = self.place(scene, s.agent, everywhere) if s.agent else None
            if s.to or named and (not spot or s.agent):
                return None
            at = (AT, thing, spot or holder or near or HERE)
            size = s.count
            if scene.grouped(AT, thing):
                scene.observe(at, size, (), source)
            else:
                scene.record(at, (at,), (), (), source, size=size)
        elif does == "same":
            scene.record(event, (), (), (), source)
        elif does == "more":
            target = to or spot or (around[0] if len(around) == 1 else None)
            if target is None:
                return None
            if not around and not (to or spot):
                return None
            giver = self.place(scene, s.agent, around) if s.agent else None
            if giver is None and (to or spot) and "ще" not in s.marks and len(around) == 1:
                giver = around[0]       # "поклав ложку в кошик": the one that is known, not another one
            if giver in around and giver != target:
                # What one had and gave is not there any more: nothing appears from nowhere.
                if not self.shrink(scene, event, self.member(scene, thing, giver), s.count, target, source):
                    return None
            else:
                self.grow(scene, event if around else (AT, thing, target), thing, target, s.count, source)
        else:
            holder = self.place(scene, s.agent, around) if s.agent else None
            start = spot if spot in around else holder if holder in around else around[0] if len(around) == 1 else None
            if start is None or named and spot not in around and named.prep in story.FROM:
                return None
            target = to or (spot if spot != start else None)
            if not self.shrink(scene, event, self.member(scene, thing, start), s.count, target, source):
                return None
        game.context.focus = (thing,)
        game.context.previous = ()
        by = scene.history[-1].by
        frame = ("fact", AT, thing, scene.history[-1].event[2]) if does == "is" else ("seen", "-", thing)
        return Reply("noted", (), by, frame)

    def scope(self, s):
        """Which words of the question say what is to be counted. None: some word is not known."""
        found = {self.marks.get(w) for w in s.marks}
        verb = {self.marks[v] for v in s.verbs if v in self.marks}
        if s.verbs and not verb and self.does(s.verbs) != "is":
            return None
        found |= verb
        return None if None in found else "all" if "all" in found else "place"

    def count(self, game, s):
        scope = self.scope(s)
        if scope is None or s.count is not None or len(s.places) > 1:
            return None
        scene = game.context.scene
        thing = self.thing(scene, s.thing)
        if thing not in self.things(scene):
            return None
        changed = any(e.event[0] != AT and thing in e.event for e in scene.history if e.source)
        if s.past and not any(v in self.marks for v in s.verbs) and (changed or s.marks or s.thing is None):
            return None         # how many there were is another question
        around = tuple(dict.fromkeys((*self.places(scene, thing), *([p] if (p := self.origin(scene, thing)) else []))))
        place = None
        if s.places:
            together = scope == "all" and s.places[0].names[0] == "@back:plur"
            place = None if together else self.place(scene, s.places[0], around)
            if place is None and not together:
                return None
        elif scope == "place" and len(around) > 1:
            place = self.origin(scene, thing)
        members = [x for x in scene.members(AT, thing) if place in (None, scene.facts[AT, x])]
        if place is not None and not members and not scene.known(place):
            return None
        sizes = {x: scene.units[AT, x] for x in members if (AT, x) in scene.units}
        frame = ("count", AT, thing, place or "?")
        by = scene.evidence([(AT, x) for x in members]) or tuple(
            sorted({i for (r, _, x), proof in scene.departed.items() if r == AT and kind(x) == thing for i in proof}))
        game.context.focus, game.context.previous = (thing,), frame
        if None in sizes.values():
            return Reply("missing", (), by, frame)
        word = game.scale.measure(tuple((x, place or "", AT) for x in members), sizes)
        return Reply("answer", (word,), by, frame) if word else Reply("outside", (), by, frame)

    def private(self, text, known=()):
        """A question about our own things. A number of the public store is no answer to it."""
        s = story.read(self.uk, text) if text.rstrip().endswith("?") else None
        if s is None or not s.asks or s.thing is None or self.scope(s) is None:
            return False
        return (any(self.marks.get(w) == "place" for w in (*s.verbs, *s.marks))
                or any(p.names[0].startswith("@") for p in s.places) or bool(set(s.thing.names) & set(known))
                or any(set(p.names) & set(known) for p in s.places))

    def sums(self, text):
        """Is it asked how many there are in all? A reader that leaves the word out would count one place."""
        s = story.read(self.uk, text) if "?" in text else None
        return bool(s and s.asks and self.scope(s) == "all")

    def left_out(self, text):
        """"Мишка з'їла один": the thing is not named, so no other reader can know what was counted."""
        s = story.read(self.uk, text) if "?" not in text else None
        return bool(s and s.count and s.thing is None and self.does(s.verbs) in ("more", "less"))

    def counts(self, text):
        s = story.read(self.uk, text) if "?" not in text else None
        return bool(s and s.count and self.does(s.verbs))

    def mistaken(self, text, attempt):
        """"Одна синичка відлетіла" can be read as what she is like. A verb the lessons show as a change is a change."""
        if attempt.reply.status not in ("noted", "answer") or any(f[0] in ("seen", "do") for f in attempt.frames):
            return False
        read = (story.read(self.uk, part) for part in self.uk.reader.sentences(text) if "?" not in part)
        return any(s and s.count and self.does(s.verbs) in ("more", "less") for s in read)

    def first(self, text):
        return self.sums(text) or self.left_out(text)

    def step(self, game, text, near=None):
        """One simple sentence on a working copy: the readers of the lessons first, then the story."""
        loose = False
        if not self.first(text):
            before = game.context
            attempt = self.course.understand(game, text)
            loose = attempt.reply.status in ("noted", "answer") and not attempt.reply.incomplete
            if loose and attempt.aligned and not self.mistaken(text, attempt):
                return attempt
            after, game.context = game.context, before
        s = story.read(self.uk, text)
        if s:
            reply = self.count(game, s) if s.asks else self.happen(game, s, text, near)
            if reply:
                game.context.evidence = reply.by
                return Attempt(reply, (reply.frame,), True)
        parts = self.uk.reader.observations(text) if not s else None
        if parts and len(parts) > 1 and all(p.units and p.sign > 0 for p in parts):
            done = []
            for p in parts:
                each = story.read(self.uk, p.text)
                each = each and each._replace(count=p.units)
                reply = self.happen(game, each, text) if each else None
                if not reply:
                    return None
                done.append(reply)
            return Attempt(done[-1], tuple(r.frame for r in done), True)
        for left, right in story.segments(self.uk, text) if story.numbered(self.uk.reader, text) else ():
            trial = game.fork()
            trial.context = game.context.copy()
            if self.step(trial, left):
                scene = trial.context.scene.copy()
                done = scene.history[-1].event if len(scene.history) > len(game.context.scene.history) else ()
                last = self.step(trial, right, done[2] if done[:1] == (AT,) else None)
                if last:
                    # Two counts side by side in one sentence are of different things.
                    now = trial.context.scene
                    for key, value in scene.facts.items():
                        if key in now.units and now.units[key] is None and now.facts.get(key) == value and scene.units.get(key, 1):
                            now.units[key] = scene.units.get(key, 1)
                    game.context = trial.context
                    return last
        if loose:
            game.context = after
            return attempt
        return None

    def tell(self, game, text):
        """The whole turn is read, or nothing of it is kept."""
        trial = game.fork()
        trial.context = game.context.copy()
        trial.context.question = trial.context.preview = None
        trial.context.pending = trial.context.prompt = ()
        last, frames, near = None, [], None
        for part in self.uk.reader.sentences(text):
            told = len(trial.context.scene.history)
            last = self.step(trial, part.strip(), near)
            if last is None:
                return None
            # "На столі стоїть кошик і лежить три ложки": the place is said once for both.
            now = trial.context.scene.history
            near = now[-1].event[2] if len(now) > told and now[-1].event[0] == AT else None
            frames.extend(last.frames)
        if last is None:
            return None
        trial.context.scope = trial.context.scope.advance(game.context, trial.context)
        game.context = trial.context
        return last._replace(frames=tuple(frames))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))
