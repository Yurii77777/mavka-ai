"""The text game with a lasting memory of what people told of the world.

A lasting fact is kept on disk for the person who said it, with the words and
the time. In a later talk it returns to the scene as that person's saying,
below any answer of the references. What several people tell alike is told
to the others. A new thing brings one question of her own. While nobody
talks, the memory is worked on (sleep). The plain game in playroom.py is not
changed and keeps no notebook.
"""
from collections import Counter
import json
import os
import time

import playroom
from playroom import LESSONS, RELATIONS, ROOT
import forms
import own
from lang.uk import inquiry
import remember
import spelling
import session
from grounding import Ambiguity, Note
from lang.uk import recall, utter
from lang.uk.voice import Voice, partly


class Course(playroom.Course):
    def __init__(self, *, memory, clock=time.time, layer=None, **options):
        if "paths" not in options:
            # The lessons of the plain game and the lessons of this course. The plain game reads only the first.
            options["paths"] = [LESSONS / "uk.jsonl", LESSONS / "learn-uk.jsonl"]
            options.setdefault("demonstrations", json.loads((LESSONS / "follow.json").read_text(encoding="utf-8")))
        self.asked = ()
        super().__init__(**options)
        self.clock = clock
        # The agreed sayings are written beside a notebook on disk as a file of events.
        self.layer = layer if layer is not None or str(memory) == ":memory:" else f"{memory}.common.jsonl"
        # A fact lasts when no demonstrated action writes its relation and
        # the teacher did not declare the concept as changing.
        changing = {r for model in (self.rules, self.rules.changes) if model
                    for rule in model.rules.values() for effect in rule.effects for r, *_ in effect}
        declared = own.concepts(str(ROOT / "lang" / "uk" / "talk-concepts.jsonl"))
        changing |= {RELATIONS[c] for c, (_, _, changes) in declared.items() if changes and c in RELATIONS}
        self.changing = frozenset(changing)
        # Mavka asks of her own accord only about a lasting property that the
        # lessons taught her to ask and to group things by. A name tells one
        # thing from the others and is no such property.
        frames = [f for _, f in self.parser.lessons]
        grouping = {f[1] for f in frames if f[0] == "group"}
        asked = dict.fromkeys(f[1] for f in frames if f[0] == "get" and f[-1] == "?")
        # A question can be put about any thing when a lesson of it leaves the thing open.
        open_ = {p.frame[1] for bucket in self.voice.alignment.patterns.values() for _, p in bucket
                 if p.frame[0] == "get" and len(p.frame) == 4 and p.frame[3] == "?" and 2 in p.slots}
        self.askable = tuple(r for r in asked if r in grouping and r not in self.changing and r in open_)
        # What the references usually tell of a thing guides the first question.
        self.usual = Counter(rel for _, rel in self.reference.cells) if self.reference else Counter()
        # A question that proposes a value and asks whether it holds is read apart from the game.
        # So are the sentences about a property of several values, as an ability is.
        self.checks, shown, _ = playroom.speech([LESSONS / "check-uk.jsonl", LESSONS / "ability-uk.jsonl"],
                                                "check:uk", self.uk.encode)
        self.asides = Voice(self.uk, self.checks, shown, {})
        declared = json.loads((LESSONS / "relations.json").read_text(encoding="utf-8"))
        self.many = frozenset(r for r, traits in declared.items() if traits.get("many"))
        # She may ask about such a property when a lesson leaves the thing open in a question of it.
        self.askable += tuple(dict.fromkeys(
            p.frame[1] for bucket in self.checks.patterns.values() for _, p in bucket
            if p.frame[0] == "get" and len(p.frame) == 4 and p.frame[3] == "?" and 2 in p.slots
            and p.frame[1] in self.many and p.frame[1] not in self.askable))
        # How a person agrees with an answer or refuses it is a lesson of its own.
        self.verdicts = playroom.speech([LESSONS / "verdict-uk.jsonl"], "verdict:uk", self.uk.encode)[0]
        # Whether a saying is about the real world or an imagined one is a lesson too.
        self.worlds = playroom.speech([LESSONS / "world-uk.jsonl"], "world:uk", self.uk.encode)[0]
        self.verify = verifier(self)
        self.notebook = remember.Notebook(memory, remember.Policy.read(LESSONS / "memory.json"), self.many)

    def judge(self):
        """Look at the gathered ways of saying against every lesson."""
        old = [words for reader in (self.parser, self.checks, self.verdicts) for words, _ in reader.lessons]
        self.notebook.forms.judge(self.notebook.policy.voices, old)

    def state(self, frame):
        """A fact said the way the lessons say it, when they read it back as the same fact -> a sentence, or None."""
        for voice in (self.asides, self.voice):
            shown = min(voice.alignment.forms(("fact",), frame[1:]), key=lambda p: p[0], default=None)
            if shown:
                text = voice.surface(*shown, frame[1:])
                text = text[:1].upper() + text[1:] + "."
                try:
                    if {m.frame for m in voice.alignment.read(self.uk.encode(text))} == {frame}:
                        return text
                except (ValueError, Ambiguity):
                    pass
        return None

    def attempt(self, game, text, modes=None):
        self.asked = game.context.pending
        try:
            return super().attempt(game, text, modes)
        finally:
            self.asked = ()

    def interpret(self, view, part, options=(), assertion=None):
        try:
            return super().interpret(view, part, options, assertion)
        except Ambiguity as exc:
            # A short answer that names the asked property is more exact than a bare word.
            asked, frames = self.asked, getattr(exc, "frames", ())
            if not asked or not frames or any(f[0] != "fill" for f in frames):
                raise
            exact = [m for m in self.parser.read(self.uk.encode(part)) if m.frame[1] == asked[1]]
            if len(exact) != 1:
                raise
            frame, note = self.bind(view, part, exact[0], [])
            return (frame,), note

    def close(self):
        try:
            sleep(self)                 # the talks are over: the memory is worked on once more
        finally:
            self.notebook.close()


def verifier(course):
    """Ask the references her own question about a remembered fact."""
    book, reader = course.reference, course.uk.reader
    def lemmas(text):
        return {lemma for word in text.split() for lemma, *_ in reader.word(word, False)} | {text.casefold()}
    def verify(trace):
        """differs: the references prove the value wrong. agrees: they name it. Anything else is no verdict:
        another value in the references adds to hers and takes nothing from it."""
        if book is None or trace.subject.startswith("@") or trace.relation in course.many:
            return None
        if refuted(trace):
            return "differs"
        question = course.voice.express((trace.relation, trace.subject, "?"), ask=True)
        reading = book.read(question + "?")
        if reading is None or reading.status != "answer" or not reading.values:
            return None
        return "agrees" if any(lemmas(trace.value) & lemmas(v) for v in reading.values) else None
    def refuted(trace):
        """Do the references hold a proof against this value -> what they say the thing is, or ().

        Another value in the references is no proof: only their own no to her yes-or-no question is.
        """
        if book is None or trace.subject.startswith("@") or trace.relation in course.many:
            return ()
        row = trace.relation, trace.subject, trace.value
        shown = min(course.checks.forms(("check",), row), key=lambda p: p[0], default=None)
        if shown is None:
            return ()
        reading = book.read(course.asides.surface(*shown, row) + "?")
        if reading is None or reading.status != "answer" or reading.claims or getattr(reading, "counter", None) is None:
            return ()
        told = book.read(course.voice.express((trace.relation, trace.subject, "?"), ask=True) + "?")
        return tuple(told.values) if told is not None and told.status == "answer" and told.values else ()
    verify.refuted = refuted
    return verify


def events(agreed, now):
    """The agreed sayings in the one template of knowledge (kb/typed.py).

    The witness is the people of the talks, and its basis is a bare assertion:
    the weakest there is. Nothing here names a person or quotes one.
    """
    at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
    def event(name, record, voices=None):
        origin = {"source": recall.PEOPLE, "at": at, **({"rev": str(voices)} if voices else {})}
        return {"id": f"talk/{name}", "op": "assert", "origin": origin, "record": record}
    if not agreed:
        return
    yield event("witness", {"type": "witness", "witness": "talk", "of": "talk", "basis": "assertion"})
    for relation in dict.fromkeys(c.relation for c in agreed):
        yield event(f"rel/{relation}", {"type": "concept", "concept": relation, "kind": "name", "many": True})
    names = Counter()
    for c in agreed:
        names[c.subject] = max(names[c.subject], c.voices)
        names.setdefault(c.value, 0)
    for name, voices in names.items():
        yield event(f"thing/{name}", {"type": "thing", "thing": f"talk:{name}", "title": name})
        yield event(f"names/{name}", {"type": "names", "thing": f"talk:{name}", "names": {name: max(voices, 1)}})
    for c in agreed:
        yield event(f"claim/{c.subject}/{c.relation}/{c.value}", {
            "type": "claim", "stage": "talk", "witness": "talk", "thing": f"talk:{c.subject}",
            "concept": c.relation, "way": "voices", "value": {"thing": f"talk:{c.value}"}, "key": c.value}, c.voices)


def sleep(course, now=None):
    """Work done while nobody talks -> a report for every person, and the file of agreed sayings.

    1. Every person's gaps become questions for that person's next talk.
    2. Every trace is compared with the references. A contradicted one is no voice.
    3. What enough people tell alike is written as events beside the notebook.
       The file is made anew every time: a voice taken back takes its saying out.
    """
    now = course.clock() if now is None else now
    verify = course.verify if course.reference is not None else None       # nothing to compare with
    report = {m.owner: remember.rest(m, course.askable, now, verify, course.usual)
              for m in course.notebook.owners()}
    # 4. The ways of saying that people taught are judged. None is added to a reader of the lessons.
    course.judge()
    if course.layer:
        rows = [json.dumps(e, ensure_ascii=False, separators=(",", ":")) for e in events(course.notebook.agreed(), now)]
        if rows:
            draft = f"{course.layer}.draft"
            with os.fdopen(os.open(draft, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "w", encoding="utf-8") as out:
                out.write("\n".join(rows) + "\n")
            os.replace(draft, course.layer)
        elif os.path.exists(course.layer):
            os.remove(course.layer)
    return report


class Keeper:
    """The lasting memory of one person, at work on whatever scene the talk has now."""

    def __init__(self, course, memory):
        self.course, self.memory = course, memory
        self.recollected, self.cited = {}, set()
        self.claim = ()         # the traces behind the last answer: the next turn may judge them
        self.common = {}        # the facts of the scene that several other people told alike
        self.raised = set()     # the disputes she already asked about in this talk
        self.awaiting = ()      # (relation, subject) of her open question about a property of several values
        self.lost = ""          # the last sentence that no reader took
        self.heard = ""         # that sentence, for the turn that follows it
        self.offer = None       # a way of saying that waits for the person's yes
        self.tried = None       # (form, frame, the person's words, the known way): her reading that waits for a yes
        self.typo = None        # (what may be meant for what was written, the sentence): waits for a yes or for the word
        self.wording = ""       # the person's words while their meaning is heard in the known way
        self.kept = []          # the facts this turn told
        self.contest = None     # a saying against a proof that waits for its world
        self.against = ()       # what the references say of it
        self.grounds = ()       # what her last answer rested on: traces of the person, or sayings of several people
        self.proposal = ""      # her own question that proposed a value
        self.began = course.clock()

    def recollect(self, stage, keys):
        """Put the remembered sayings about these subjects into the scene."""
        scene = stage.game.context.scene
        for trace in self.memory.about(keys):
            row = trace.relation, trace.subject, trace.value
            if trace.relation in self.course.many:      # the scene holds one value of a property
                continue
            if trace.checked == "differs" or trace.world:       # her words against a proof are no fact of the scene
                continue
            if row[:2] in scene.facts or len(scene.history) >= stage.game.limit:
                continue
            mentions = tuple((k, m) for k, m in json.loads(trace.mentions))
            scene.record(row, (row,), source=(Note(trace.said, None, mentions),))
            self.recollected[row] = trace
        for shared in self.memory.common(keys):
            row = shared[:3]
            if shared.relation in self.course.many:
                continue
            # The references are asked at once: sleep may not have compared the voices yet.
            if (row[:2] in scene.facts or len(scene.history) >= stage.game.limit
                    or self.course.verify(shared) == "differs"):
                continue
            scene.record(row, (row,), source=(Note("", None, ()),))
            self.common[row] = shared
        return tuple(keys)

    def review(self, stage):
        """A ground that left the notebook since the last turn takes its fact out of the scene.

        A person may take a voice back, or sleep may find a proof, while this talk goes on.
        """
        scene = stage.game.context.scene
        subjects = [row[1] for row in (*self.common, *self.recollected)]
        if not subjects:
            return
        shared = {tuple(c[:3]) for c in self.memory.common(subjects)}
        live = {t.id for t in self.memory.about(subjects) if t.real}
        for row in ([r for r in self.common if r not in shared]
                    + [r for r, t in self.recollected.items() if t.id not in live]):
            self.common.pop(row, None)
            self.recollected.pop(row, None)
            if scene.facts.get(row[:2]) == row[2]:
                del scene.facts[row[:2]]
                scene.sources.pop(row[:2], None)

    def remind(self, stage, text):
        self.review(stage)
        view, keys = self.course.view(stage.game), []
        for mention in self.course.uk.reader.spoken(text):
            try:
                keys.append(view.key(mention))
            except Ambiguity:
                pass
        return self.recollect(stage, keys)

    def question(self, stage, frame):
        return self.course.voice.render(playroom.Reply("ask", frame=frame), stage.game.context.scene)

    def wonder(self, stage, out, subject, relation, now, text=None):
        """Ask one question of her own. The reply fills the open fact as any answer does."""
        self.memory.asked(subject, relation, now)
        if relation in self.course.many:
            course, value = self.course, self.memory.guess(relation, subject)
            shown = min(course.checks.forms(("check",), (relation, subject, value)), key=lambda p: p[0],
                        default=None) if value else None
            if shown:
                # The things alike have this value: she proposes it and waits for a yes or a no.
                question, self.awaiting = course.asides.surface(*shown, (relation, subject, value)), (relation, subject, value)
            else:
                question = course.asides.express((relation, subject, "?"), ask=True)
                self.awaiting = relation, subject
            question = question[:1].upper() + question[1:] + "?"
            self.proposal = question
            self.claim = ()             # the reply answers her question, not her last answer
        else:
            reply = stage.game.play([("seek", relation, subject, "?")])
            if reply.status != "ask":
                return False
            question = self.question(stage, reply.frame)
        out["text"] = text(question) if text else out["text"] + " " + question
        out["asks"] = {"subject": subject, "relation": relation}
        return True

    def keep(self, stage, text, before, now):
        """Write the lasting facts of this turn -> statuses, new subjects, all subjects."""
        course, memory, scene = self.course, self.memory, stage.game.context.scene
        statuses, fresh, learned, refused = [], [], [], 0
        for step in scene.history[before:]:
            event = step.event
            if event[0] == "deny" and len(event) == 4:
                memory.deny(*event[1:], now)
                self.recollected.pop(event[1:], None)
                continue
            # A participant of the talk is no thing of the world: who the person is stays in the talk.
            if (len(event) != 3 or not step.source or event[0] in course.changing or event[1].startswith("@")
                    or type(event[2]) is not str or scene.facts.get(event[:2]) != event[2]):
                continue
            mentions = [[k, m] for n in step.source for k, m in n.mentions if k in event[1:]]
            try:
                json.dumps(mentions)
            except TypeError:
                mentions = []
            if not memory.known(event[1]):
                fresh.append(event[1])
            said = " ".join(dict.fromkeys(n.said for n in step.source if n.said)) or text
            said = self.wording or said
            statuses.append(memory.learn(*event, said, mentions, now))
            trace = next((t for t in memory.about([event[1]]) if (t.relation, t.value) == (event[0], event[2])), None)
            against = course.verify.refuted(trace) if trace else ()
            if against:
                # The references hold a proof against it: it stays the words of the person, not a fact.
                memory.check(trace, "differs")
                scene.facts.pop(event[:2], None)
                scene.sources.pop(event[:2], None)
                refused += 1
                if not trace.world:
                    self.contest, self.against = trace, against
                continue
            self.recollected.pop(event, None)       # told anew in this talk
            self.kept.append(event)
            self.common.pop(event, None)
            learned.append(event[1])
        if refused and refused == len(scene.history) - before:
            # Nothing else was told in this turn: the scene is as if it had not been said.
            del scene.history[before:]
        return statuses, fresh, learned

    def cite(self, stage, out, now):
        """Say whose words an answer rests on. A weak trace asks to be told again."""
        memory, context = self.memory, stage.game.context
        history = context.scene.history
        traces = [self.recollected[history[i].event] for i in out["by"]
                  if i < len(history) and history[i].event in self.recollected]
        self.claim = self.grounds = tuple(traces)
        shared = [self.common[history[i].event] for i in out["by"]
                  if i < len(history) and history[i].event in self.common]
        if shared and not traces:
            self.grounds = tuple(shared)
            out["text"] += " " + recall.common(min(c.voices for c in shared))
            out["common"] = [{"voices": c.voices, "first": c.first} for c in shared]
        traces = [t for t in traces if t.id not in self.cited]
        if not traces:
            return False
        self.cited.update(t.id for t in traces)
        weak = [t for t in traces if t.strength(now) < memory.policy.firm]
        if weak:
            # Saying it again refreshes the trace. Another value revises it.
            trace = weak[0]
            context.pending = ("fact", trace.relation, trace.subject, "?")
            out["text"] = recall.faint(out["text"], trace.first, now, self.question(stage, context.pending))
            out["asks"] = {"subject": trace.subject, "relation": trace.relation}
        else:
            out["text"] += " " + recall.source(min(t.first for t in traces), now)
        for trace in traces:
            if trace not in weak:
                memory.recall(trace, now)
        out["recalled"] = [{"said": t.said, "first": t.first, "strength": round(t.strength(now), 4)}
                           for t in traces]
        return bool(weak)

    def verdict(self, stage, text):
        """A yes or a no to the answer just given from memory -> (her reply, the rest of the turn, a question), or None.

        Agreement makes the trace firmer. A refusal retires it. What follows
        the verdict after a comma is the rest of the turn: the caller hears it
        as any turn. The question asks what is right: the caller puts it when
        the rest did not say. When the answer rested on several traces, a bare
        no does not say which of them is wrong, and nothing is retired.
        """
        claim, self.claim = self.claim, ()
        if not claim:
            return None
        course, memory, context = self.course, self.memory, stage.game.context
        def read(words):
            try:
                return {m.frame[0] for m in course.verdicts.read(course.uk.encode(words))}
            except (ValueError, Ambiguity):
                return set()
        heads, rest = read(text), ""
        if len(heads) != 1 and "," in text:
            head, _, rest = text.partition(",")
            heads, rest = read(head), rest.strip()
        if len(heads) != 1:
            return None
        now = course.clock()
        current = {t.id: t for t in memory.about([t.subject for t in claim])}
        claim = [current[t.id] for t in claim if t.id in current]
        out = {"from": "play", "status": "noted", "values": (), "by": (), "incomplete": False,
               "text": "", "evidence": []}
        if heads == {"agree"} and claim:
            for trace in claim:
                memory.confirm(trace, now)
            context.pending = ()
            out["text"], out["memory"] = recall.CONFIRMED, ["confirmed"]
            return out, rest, None
        if heads != {"refuse"} or len(claim) != 1:
            return None
        trace, = claim
        before = len(context.scene.history)
        if stage.game.play([("deny", trace.relation, trace.subject, trace.value)]).status != "noted":
            return None
        self.keep(stage, text, before, now)
        out["text"], out["memory"] = recall.DENIED, ["denied"]
        return out, rest, (trace.subject, trace.relation)

    def judge(self, stage, text, hear):
        """The whole turn after an answer from memory -> her reply, or None when the turn is no verdict."""
        judged = self.verdict(stage(), text)
        if not judged:
            return None
        out, rest, ask = judged
        if rest:
            result = hear(rest)
            if result and result.get("from") == "play" and result.get("status") == "noted":
                return result
        if ask:
            self.wonder(stage(), out, *ask, self.course.clock(), recall.denied)
        return out

    def begin(self):
        self.heard, self.lost, self.kept = self.lost, "", []

    def worldly(self, text):
        """Her question about the world of a saying got a reply -> her reply, or None."""
        trace, self.contest = self.contest, None
        if trace is None:
            return None
        try:
            heads = {m.frame[0] for m in self.course.worlds.read(self.course.uk.encode(text))}
        except (ValueError, Ambiguity):
            return None
        if len(heads) != 1:
            return None
        world = next(iter(heads))
        self.memory.world(trace, world)
        return {"from": "play", "status": "noted", "values": (), "by": (), "incomplete": False,
                "text": recall.PLAY if world == "play" else recall.REAL, "evidence": [], "world": world}

    def why(self, text):
        """A why after an answer from memory shows the words it rested on."""
        grounds, self.grounds = self.grounds, ()
        if not grounds or not inquiry.asks_why(text):
            return None
        now = self.course.clock()
        shown = dict.fromkeys(recall.because(g.said, g.first, now) if isinstance(g, remember.Trace)
                              else recall.common(g.voices) for g in grounds)
        return {"from": "play", "status": "proof", "values": (), "by": (), "incomplete": False, "evidence": [],
                "text": " ".join(shown)}

    def beside(self, result, keys):
        """An answer of the references about a thing she was told otherwise of names those words too."""
        if not result or result.get("from") != "reference" or not result.get("text"):
            return result
        for trace in self.memory.about(keys):
            if trace.checked == "differs" and trace.relation not in self.course.many:
                result["text"] += " " + (recall.inplay if trace.world == "play" else recall.yousaid)(trace.value)
        return result

    def end(self, text, result):
        """Remember a sentence that no reader took: the next turn may say the same in a way she reads."""
        self.lost = text if self.unread(result) else ""
        return result

    @staticmethod
    def unread(result):
        r = result or {}
        return (result is None or r.get("unfamiliar")
                or r.get("status") == "unread" and r.get("from") in ("play", "reference")
                or r.get("from") == "talk" and "told" in r and not r["told"] and not r.get("key"))

    def attempt(self, text, hear):
        """A sentence that no reader took, tried with the ways of saying that people taught -> her reply, or None.

        She says the meaning in the way she knows and asks. When this person
        confirmed enough of her readings of the form, she takes it at once.
        """
        course, book = self.course, self.memory.book.forms
        try:
            found = book.read(self.memory.owner, course.uk.encode(text))
        except (ValueError, Ambiguity):
            return None
        if not found or any(str(v).startswith("@") for v in found[1][2:]):
            return None
        form, frame = found
        known = course.state(frame)
        if not known:
            return None
        if book.trials(self.memory.owner, form) >= self.memory.policy.trials:
            return self.meaning(text, known, hear)
        self.tried, self.claim, self.awaiting, self.grounds = (form, frame, text, known), (), (), ()
        return {"from": "play", "status": "ask", "values": (), "by": (), "incomplete": False,
                "text": recall.meant(known), "evidence": [], "asks": {"meaning": True}}

    def meaning(self, said, known, hear):
        """Hear the known way as a turn, with every check of one, and keep the words that the person said."""
        self.lost, self.wording = "", said
        try:
            return hear(known)
        finally:
            self.wording = ""

    def verdict_on(self, text):
        """A yes or a no to her question -> (heads, the rest of the turn after a comma)."""
        heads, rest = self.heads(text), ""
        if len(heads) != 1 and "," in text:
            head, _, rest = text.partition(",")
            heads, rest = self.heads(head), rest.strip()
        return heads, rest

    def refusal(self, rest, hear):
        """Her thought was wrong: what follows the no is heard, or she asks to say it another way."""
        self.lost = ""
        if rest:
            result = hear(rest)
            if result and not self.unread(result):
                return result
        return {"from": "play", "status": "noted", "values": (), "by": (), "incomplete": False,
                "text": recall.MISREAD, "evidence": []}

    def respell(self, text):
        """Put right the words whose mistake this person confirmed before."""
        book, fix = self.memory.spelling, {}
        for word in {w.lower() for w in utter.words(text)}:
            meant = book.meant(word)
            if meant and not self.memory.known(word):
                fix[word] = meant
        return recall.respelled(text, fix) if fix else text

    def misspelled(self, stage, text, understood, rank):
        """A sentence without sense that holds an unknown word -> her question what was meant, or None."""
        dictionary, memory = self.course.uk.reader.m, self.memory
        scene = stage.game.context.scene
        own = memory.words() | {s for _, s in scene.facts if type(s) is str and not s.startswith("@")}
        odd = [w for w in dict.fromkeys(t.lower() for t in utter.words(text))
               if len(w) >= spelling.SHORT and w.replace("'", "").isalpha() and w not in own and not dictionary.word_is_known(w)]
        if not 0 < len(odd) <= 3:
            return None
        def levels(word):
            refused = memory.spelling.refused(word)
            # The words of this person come first: a thing they told of is what they most likely mean.
            for near in spelling.neighbours(word, recall.LETTERS, lambda w: w in own or dictionary.word_is_known(w),
                                            lambda w: (w not in own, rank(w))):
                yield [w for w in near if w not in refused]
        lemmas = lambda w: {k for k, *_ in self.course.uk.reader.word(w, False)}
        choices = spelling.repair(odd, levels, lambda fix: any(w in own for w in fix.values())
                              or understood(recall.respelled(text, fix)), lambda a, b: bool(lemmas(a) & lemmas(b)))
        if not choices:
            return None
        self.typo, self.claim, self.awaiting, self.grounds = (choices, text), (), (), ()
        return {"from": "play", "status": "ask", "values": (), "by": (), "incomplete": False,
                "text": recall.misspelled(choices), "evidence": [], "asks": {"spelling": list(choices)}}

    def spelled(self, text, hear):
        """Her question about a misspelled word got a reply -> her reply, or None."""
        typo, self.typo = self.typo, None
        if not typo:
            return None
        choices, wrong = typo
        heads, rest = self.verdict_on(text)
        named = {w.lower() for w in utter.words(text)}
        chosen = [f for f in choices if named == set(f.values())]       # the reply is the very word
        if heads == {"agree"} and not rest and len(choices) == 1:
            chosen = choices
        if len(chosen) == 1:
            self.memory.spelling.keep(chosen[0], True)
            self.lost = ""
            return hear(recall.respelled(wrong, chosen[0]))
        if heads != {"refuse"}:
            return None
        for fix in choices:
            self.memory.spelling.keep(fix, False)
        return self.refusal(rest, hear)

    def meant(self, text, hear):
        """Her question whether she read a new way of saying right got a reply -> her reply, or None."""
        tried, self.tried = self.tried, None
        if not tried:
            return None
        form, frame, said, known = tried
        book, owner, now = self.memory.book.forms, self.memory.owner, self.course.clock()
        heads, rest = self.verdict_on(text)
        if heads == {"agree"} and not rest:
            book.confirm(owner, form, frame, now)
            return self.meaning(said, known, hear)
        if heads != {"refuse"}:
            return None
        book.refuse(owner, form, now)
        self.course.judge()
        return self.refusal(rest, hear)

    def same(self, out):
        """This turn told one fact right after an unread sentence that holds the same words: is it the same thought?"""
        heard, self.heard = self.heard, ""
        if not heard or len(self.kept) != 1 or any(t[:1].isupper() for t in heard.split()[1:]):
            return False        # a capital inside the sentence may be the name of someone
        try:
            words = self.course.uk.encode(heard)
        except (ValueError, Ambiguity):
            return False
        pattern = forms.pair(words, ("fact", *self.kept[0]))
        if not pattern:
            return False
        self.offer, self.claim, self.awaiting = pattern, (), ()
        out["text"] += " " + recall.SAME
        out["asks"] = {"form": True}
        return True

    def sameness(self, text):
        """Her question whether two sentences say the same got a reply -> her reply, or None."""
        offer, self.offer = self.offer, None
        if not offer:
            return None
        heads = self.heads(text)
        out = {"from": "play", "status": "noted", "values": (), "by": (), "incomplete": False,
               "text": recall.OK, "evidence": []}
        if heads == {"agree"}:
            if self.memory.book.forms.vote(self.memory.owner, offer, self.course.clock()):
                out["text"], out["form"] = recall.LEARNED, True
                self.course.judge()         # she may try it in the very next turn
            return out
        return out if heads == {"refuse"} else None

    def answer(self, stage, text):
        """Her short answer to an open question about a property of several values -> her reply, or None."""
        awaiting, self.awaiting = self.awaiting, ()
        if not awaiting:
            return None
        relation, subject, *proposed = awaiting
        frames = self.aside(text)
        if len(frames) == 1 and next(iter(frames))[:2] == ("fill", relation):
            return self.told(relation, subject, next(iter(frames))[2], text)
        heads = self.heads(text) if proposed else set()
        if heads == {"agree"}:
            # The value was her thought. The yes is kept with her question and is no voice for other people.
            return self.told(relation, subject, proposed[0], recall.agreed(self.proposal, text), "agreed")
        if heads == {"refuse"}:
            self.memory.deny(relation, subject, proposed[0], self.course.clock())
            return {"from": "play", "status": "noted", "values": (), "by": (), "incomplete": False,
                    "text": recall.NOTED["new"], "evidence": [], "memory": ["denied"]}
        return None

    def heads(self, text):
        try:
            return {m.frame[0] for m in self.course.verdicts.read(self.course.uk.encode(text))}
        except (ValueError, Ambiguity):
            return set()

    def aside(self, text):
        try:
            return {m.frame for m in self.course.checks.read(self.course.uk.encode(text))}
        except (ValueError, Ambiguity):
            return set()

    def told(self, relation, subject, value, text, origin=None):
        status = self.memory.learn(relation, subject, value, self.wording or text, [], self.course.clock(), origin)
        out = {"from": "play", "status": "noted", "values": (), "by": (), "incomplete": False,
               "text": recall.noted([status]), "evidence": [], "memory": [status]}
        self.kept.append((relation, subject, value))
        self.same(out)
        return out

    def several(self, frame, text):
        """A sentence about a property of several values. It is kept in the memory and never in the scene."""
        course, memory, now = self.course, self.memory, self.course.clock()
        mode, relation, *rest = frame
        out = {"from": "play", "status": "answer", "values": (), "by": (), "incomplete": False,
               "text": "", "evidence": []}
        if any(x.startswith("@") for x in rest):        # a participant of the talk is no thing of the world
            return None
        if mode == "fact":
            return self.told(relation, rest[0], rest[1], text)
        if mode == "deny":
            memory.deny(relation, rest[0], rest[1], now)
            return dict(out, status="noted", text=recall.NOTED["new"], memory=["denied"])
        if mode == "all":
            holders = memory.holders(relation, rest[1])
            return dict(out, text=recall.listing(holders), values=tuple(holders)) if holders else None
        subject = rest[0]
        mine = memory.values(relation, subject)
        told = memory.common([subject])
        told = [c for c in told if c.relation == relation]
        values = list(dict.fromkeys([t.value for t in mine] + [c.value for c in told]))
        if mode == "get":
            if not values:
                return dict(out, status="missing", text=recall.UNSURE) if memory.known(subject) else None
            out["text"], out["values"] = recall.listing(values), tuple(values)
            self.source(out, mine, told, now)
            return out
        if mode != "check":
            return None
        value = rest[1]
        if value in values:
            out["text"], out["values"] = recall.YES, (value,)
            self.source(out, [t for t in mine if t.value == value], [c for c in told if c.value == value], now)
            return out
        if memory.refused(relation, subject, value):
            return dict(out, text=recall.NO)
        if values:
            return dict(out, status="missing", text=recall.other(recall.listing(values)))
        return dict(out, status="missing", text=recall.UNSURE) if memory.known(subject) else None

    def source(self, out, mine, told, now):
        """Say where an answer from the memory comes from. The next turn may judge the person's own sayings."""
        earlier = [t for t in mine if t.first < self.began]
        self.claim = tuple(mine)
        self.grounds = tuple(mine) or tuple(told)
        if earlier:
            out["text"] += " " + recall.source(min(t.first for t in earlier), now)
            for trace in earlier:
                if trace.strength(now) >= self.memory.policy.firm:
                    self.memory.recall(trace, now)
            out["recalled"] = [{"said": t.said, "first": t.first, "strength": round(t.strength(now), 4)}
                               for t in earlier]
        elif told and not mine:
            out["text"] += " " + recall.common(min(c.voices for c in told))
            out["common"] = [{"voices": c.voices, "first": c.first} for c in told]

    def check(self, stage, text):
        """A sentence that only the lessons apart from the game read -> her reply, or None.

        A question that proposes a value: yes needs the very fact, no needs a
        refusal of the very value. Another known value rules nothing out: a
        thing can be of several kinds.
        """
        course, memory = self.course, self.memory
        frames = self.aside(text)
        if len(frames) != 1:
            return None
        frame, = frames
        if frame[1] in course.many:
            return self.several(frame, text)
        if frame[0] != "check":
            return None
        (_, relation, subject, value), = frames
        scene = stage.game.context.scene
        self.recollect(stage, (subject,))
        out = {"from": "play", "status": "answer", "values": (), "by": (), "incomplete": False,
               "text": "", "evidence": []}
        known = scene.facts.get((relation, subject))
        if known == value:
            out["by"] = (max(i for i, step in enumerate(scene.history) if step.event == (relation, subject, value)),)
            out["text"], out["values"] = recall.YES, (value,)
            self.cite(stage, out, course.clock())
            return out
        if (any(step.event == ("deny", relation, subject, value) for step in scene.history)
                or memory.refused(relation, subject, value)):
            out["text"] = recall.NO
            return out
        out["status"] = "missing"
        if known is not None:
            reply = stage.game.play([("get", relation, subject, "?")])
            if reply.status != "answer":
                return None
            out["text"] = recall.other(course.voice.render(reply, scene))
            return out
        if scene.known(subject) or memory.known(subject):
            out["text"] = recall.UNSURE
            return out
        return None

    def dispute(self, stage, out, subjects):
        """People told it differently and nobody is right yet: she asks this person too, once in a talk."""
        for relation, subject in self.memory.disputed(subjects):
            if (relation, subject) not in self.raised and relation in self.course.askable:
                self.raised.add((relation, subject))
                if self.wonder(stage, out, subject, relation, self.course.clock(), recall.disputed):
                    return True
        return False

    def unfamiliar(self, stage, text):
        """One common noun, unknown to the scene, the memory and the references, in an unread turn."""
        course = self.course
        words = [m for m in course.uk.reader.spoken(text) if m["how"] == "noun"]
        if len(words) != 1 or course.reference and any(course.reference.bindings(text)):
            return None
        key = words[0]["label"].lower()
        common = any(p == "NOUN" for _, p, *_ in course.uk.reader.word(key, False))
        if not common or stage.game.context.scene.known(key) or self.memory.known(key):
            return None
        relation = remember.gap((), course.askable, self.memory.experience(key) + course.usual)
        return (key, relation) if relation else None

    def study(self, stage, text, out, before, reminded):
        """After a turn of the scene: keep, cite, and ask about one gap."""
        course, memory, now = self.course, self.memory, self.course.clock()
        context = stage.game.context
        scene = context.scene
        statuses, fresh, learned = self.keep(stage, text, before, now)
        if statuses and out["status"] == "noted":
            out["text"] = recall.noted(statuses) + (partly(out.get("unheard", ())) if out["incomplete"] else "")
            out["memory"] = statuses
            if self.contest:
                out["text"], out["asks"] = recall.contested(self.against), {"world": True}
                stage.game.context.pending = None
                return
            if self.same(out):
                return
        if out["status"] == "answer" and self.cite(stage, out, now):
            return
        if context.pending or context.question is not None:
            return
        if out["status"] in ("noted", "answer"):
            target = None
            for subject in fresh:
                # A value she has grounds to propose comes before an open question.
                relation = next((r for r in course.askable if r in course.many
                                 and not memory.values(r, subject) and memory.guess(r, subject)), None)
                relation = relation or remember.gap({r for r, s in scene.facts if s == subject}, course.askable,
                                                    memory.experience(subject) + course.usual)
                if relation:
                    target = subject, relation
                    break
            target = target or memory.wondering([*learned, *reminded])
            if target:
                self.wonder(stage, out, *target, now)
        elif out["status"] == "missing":
            self.dispute(stage, out, reminded)
        elif out["status"] == "unread":
            target = self.unfamiliar(stage, text)
            if target:
                self.wonder(stage, out, *target, now, recall.unknown)


class Learner(playroom.PlaySession):
    keeper = None

    @property
    def memory(self):
        return self.keeper.memory if self.keeper else None

    def bind(self, user):
        """Attach the lasting memory of one person."""
        self.keeper = Keeper(self.course, self.course.notebook.memory(user))
        return self

    @property
    def rests(self):
        return self.course.notebook.policy.idle

    def rest(self):
        return sleep(self.course)

    def fresh(self):
        # A replay of saved turns reads no notebook and writes none.
        return Learner(self.course)

    def restore(self, state):
        super().restore(state)
        if self.keeper:
            self.keeper = Keeper(self.course, self.keeper.memory)
        return self

    def hear(self, text, modes=None):
        if self.keeper is None or self.game.context.parent is not None:
            return super().hear(text, modes)
        keeper = self.keeper
        out = (keeper.worldly(text) or keeper.why(text) or keeper.sameness(text)
               or keeper.meant(text, lambda known: self.attend(known, modes))
               or keeper.judge(lambda: self, text, lambda rest: self.attend(rest, modes)) or keeper.answer(self, text))
        if out:
            keeper.lost = ""
            return out
        return self.attend(text, modes)

    def attend(self, text, modes=None):
        keeper = self.keeper
        keeper.begin()
        reminded = keeper.remind(self, text)
        before = len(self.game.context.scene.history)      # what was recollected is not told anew
        out = super().hear(text, modes)
        if out.get("from") == "play" and self.game.context.parent is None:
            if out.get("status") == "unread":
                checked = keeper.check(self, text)
                checked = checked or keeper.attempt(text, lambda known: self.attend(known, modes))
                if checked:
                    return keeper.end(text, checked)
            keeper.study(self, text, out, before, reminded)
        return keeper.end(text, keeper.beside(out, reminded))


def hub(*, memory, reference=playroom.REFERENCE):
    return session.Hub(lambda: Course(reference=reference, memory=memory), Learner)
