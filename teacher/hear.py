# hear.py - a talk with the model as a user has it: every line is said to it, and what it does is shown.
# A fact of the user's own is kept for that user (kb/own.py), a question about it is answered from the talk, any
# other question goes to the store. The reader of the words (lang/uk/utter.py) and the weights of its marks
# (a local fit or the weights shipped with the reader) are given to the core here.
#
# usage: python3 -I teacher/hear.py data/kb data/tok.json "Оля дала Ірі ключ." "Іра поклала його в шухляду." "Де ключ?"
#        python3 -I teacher/hear.py data/kb data/tok.json            lines from the keyboard, an empty line ends
#        What --user told of the world lasts between the talks, in memory.sqlite beside the store. --no-remember turns it off.
#        python3 -I teacher/hear.py --play                            the lessons alone, no store
import argparse
import sys, os
from pathlib import Path
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "kb")); sys.path.insert(0, HERE); os.environ.setdefault("LIVE", "1")
import own, session, introduce, turn
from reading import Reader, utter
from kb import KB
from lang.uk import inquiry as language, recall
from dialog_research import Investigator
from critical import Critical
from learning import Journal
from interaction import Stage, evaluate, restore_context
from episode import Reply
from game import VIEW
from grounding import Ambiguity
from lang.uk.voice import MESSAGES, partly
from playroom import Course, REFERENCE, REJECTED

DEFAULT = object()

class Conversation(session.Session):
    """One dialogue, with separate personal, public and imaginary evidence."""
    topic = None
    handling = None
    seed = ()
    keeper = None                                    # the lasting memory of the user, when the course has a notebook (teacher/learner.py)

    @property
    def memory(self):
        return self.keeper.memory if self.keeper else None

    def close(self):
        if getattr(self.stage.course, "notebook", None) is not None:
            self.stage.course.close()                # the memory is worked on once more, then the notebook is closed

    @property
    def rests(self):                                 # seconds of quiet after which the memory is worked on, or None without a notebook
        book = getattr(self.stage.course, "notebook", None)
        return book.policy.idle if book else None

    def rest(self):
        from learner import sleep
        return sleep(self.stage.course)

    def bind(self, user):
        """Attach what this user and other people told of the world. Who the user is stays in the talk."""
        book = getattr(self.stage.course, "notebook", None)
        if book is None:
            return self
        from learner import Keeper
        memory = book.memory(user)
        self.keeper = Keeper(self.stage.course, memory)
        return self

    def settle(self):
        """After a replay the lasting facts come from the notebook alone: it knows what was taken back since."""
        if not self.keeper:
            return
        changing, context = self.keeper.course.changing, self.stage.game.context
        while context is not None:
            for row in [r for r in context.scene.facts if r[0] not in changing and not str(r[1]).startswith("@")]:
                del context.scene.facts[row]
                context.scene.sources.pop(row, None)
            context = context.parent

    def requests(self, text):
        """Does the turn ask her to do something -> an unread request is a thing she cannot do, not a fact."""
        try:
            words = self.stage.course.uk.encode(text)
        except (ValueError, Ambiguity):
            return False
        return bool(words and words[0]) and words[0][0][1][:2] == ("VERB", "impr") and not text.rstrip().endswith("?")

    @property
    def b(self):
        return self.own.b + self.stage.b + sum(1 + len(t.encode()) for t, _ in self.seed)

    def fresh(self):
        state = super().fresh()
        state.topic = state.handling = None
        state.seed = ()
        state.keeper = None
        state.stage = Stage(self.stage.course)
        return state

    def independent(self, text, *, named=False):
        """Can the public reader justify a topic switch without an earlier subject?"""
        alone = session.Alone(self.kb, text)
        if named and alone.named is None and not alone.context.get("complete"):
            return False
        answer = alone.r or {}
        return bool(alone.context.get("complete") or answer.get("bond") or answer.get("level") == "sure"
                    or alone.named is not None and answer.get("clarify"))

    def compete(self, text, modes, profile, clauses):
        q = self.talk.question
        hint = self.reader.fragment(text) if q else None
        if hint and (q.goal[0] == "public" or q.refine(hint, self.talk.describe)):
            return None, ()
        if self.investigator and self.investigator.memory and not text.rstrip().endswith("?") and (
                language.control(text)[0] or language.assertion(self.reader, self.kb.concept_types(), text)):
            return None, ()
        return evaluate(self.talk, clauses, profile, self.stage, text, modes, self.seed,
                        self.independent)

    def address(self, text, reading, clauses, modes=None):
        answer = self.stage.consult(text, modes)
        if answer:
            self.stage.pause()
            self.topic = self.explanation = self.talk.question = None
            self.seed = ()
            self.frames = []
            return answer
        reply = self.intro.answer(text, self.topic, after_name=self.topic == "speaker", reading=reading,
                                  context=self.stage.game.context)
        if (reply and reply["topic"] == "skill:unknown" and clauses and reading.arguments
                and self.independent(text, named=True)):
            reply = None
        if self.stage.imagined:
            move = None if reply else self.stage.offer(text, modes)
            if not reply and move is None:
                return self.stage.render(Reply("full"))
        else:
            move, self.seed = self.compete(text, modes, reply, clauses)
        if move:
            self.stage, response = move.commit(self.stage)
            self.topic = self.explanation = self.talk.question = None
            return response
        self.stage.pause()
        if reply:
            if reply["topic"] != "evidence":
                self.topic = reply["topic"]
            self.explanation = None
            self.frames = []
            self.talk.question = None
        return reply

    @turn.scoped
    def hear(self, text):
        result = self.converse(text)
        if result and self.requests(text):
            if result.get("from") == "talk" and "told" in result and not result["told"]:
                result["request"] = True
            elif result.get("from") == "play" and result.get("status") == "unread":
                result["text"] = MESSAGES["unable"]
        return result

    def converse(self, text):
        keeper = self.keeper
        if keeper is None or self.stage.imagined:
            return self.listen(text)
        out = (keeper.worldly(text) or keeper.why(text) or keeper.sameness(text)
               or keeper.meant(text, self.attend) or keeper.spelled(text, self.attend)
               or keeper.judge(lambda: self.stage, text, self.attend) or keeper.answer(self.stage, text))
        if out:
            keeper.lost = ""
            return out
        return self.attend(text)

    def attend(self, text):
        keeper = self.keeper
        keeper.begin()
        text = keeper.respell(text)
        reminded = keeper.remind(self.stage, text)
        return keeper.end(text, keeper.beside(self.attended(text, reminded), reminded))

    @staticmethod
    def grounded(result):
        """Was the sentence read, and not only guessed at?"""
        r = result or {}
        if r.get("from") == "play":
            return r.get("status") not in {"unread", "missing", *REJECTED}
        if r.get("from") == "reference":
            return r.get("status") in ("answer", "tentative", "proof")
        return bool(r.get("level") == "sure" or r.get("bond") or r.get("told") or r.get("research"))

    def understands(self, text):
        """Would the sentence be read? A talk of its own tries it and leaves nothing behind."""
        if self.keeper and self.keeper.aside(text):
            return True
        return self.grounded(self.fresh().hear(text))

    def usage(self, word):
        """The place of a word among the words of the store, the most used first."""
        vectors = self.kb.vec()
        place = vectors.id.get(word) if vectors else None
        return float("inf") if place is None else place

    def attended(self, text, reminded):
        keeper = self.keeper
        before = len(self.stage.game.context.scene.history)       # what was recollected is not told anew
        before_turn = self.stage
        result = self.listen(text)
        stage, now = self.stage, keeper.course.clock()
        if stage.imagined:
            return result
        seen = result or {}
        sure = (seen.get("status") != "unread" if seen.get("from") == "play"
                else seen.get("level") == "sure" or seen.get("from") == "reference" and seen.get("status") == "answer")
        ask = lambda: {"from": "play", "status": "ask", "values": (), "by": (), "incomplete": False,
                       "text": "", "evidence": []}
        if not sure:
            # No reader gave a sure answer: a yes-or-no question about a thing she was told of is answered from that.
            checked = keeper.check(stage, text)
            if not checked and keeper.unread(result):
                checked = keeper.attempt(text, self.attend)
            if checked:
                return checked
        if not self.grounded(result):
            asked = keeper.misspelled(stage, text, self.understands, self.usage)
            if asked:
                self.stage = before_turn        # nothing has happened yet: the word was only misspelled
                return asked
        if seen.get("from") == "play":
            keeper.study(stage, text, result, before, reminded)
            return result
        if not sure and not stage.game.context.pending:
            # The store has no sure answer, and people told of the thing differently: their dispute comes first.
            out = ask()
            if keeper.dispute(stage, out, reminded):
                return out
        if seen.get("from") == "talk" and "told" in seen and not seen["told"]:
            target, out = None if self.requests(text) else keeper.unfamiliar(stage, text), ask()
            if target and keeper.wonder(stage, out, *target, now, recall.unknown):
                out["unfamiliar"] = True        # the sentence itself is still unread
                return out
        return result

    @turn.scoped
    def listen(self, text):
        if self.topic == "welcome":
            text = introduce.uk.complete_name(self.reader, text)
        reading = self.intro.topics.words(text)
        clauses = () if self.stage.imagined else self.stage.course.read(text)
        reply = self.address(text, reading, clauses)
        if reply:
            return reply
        self.topic = None
        self.handling = reading
        try:
            result = super().hear(text, clauses=clauses)
        finally:
            self.handling = None
        if self.seed:
            if not result or result.get("from") != "talk" or result.get("unread") or result.get("conflict"):
                self.seed = ()
            elif not (result.get("told") or result.get("key")):
                # An unanswered lookup adds no evidence. Keep the preceding
                # observations only when the lookup referred back to them.
                *before, (_, roles) = self.seed
                self.seed = (tuple(before) if "key" in result and not result.get("clarify")
                             and any(roles & args for _, args in before) else ())
        if result and result.get("clarify") and result.get("from") == "talk" and self.talk.question:
            pair = self.reader.contrast(self.talk.question, self.talk.things)
            if pair:
                result["contrast"] = pair
        if result and result.get("from") == "talk" and introduce.uk.named(self.talk, result):
            self.topic = "speaker"
        return result

    @turn.scoped
    def ask(self, q, *args, **kw):
        reading = self.handling or self.intro.topics.words(q)
        if self.handling is None:
            clauses = () if self.stage.imagined else self.stage.course.read(q)
            reply = self.address(q, reading, clauses, set(VIEW) | {"again", "why"})
            if reply:
                return reply
            self.topic = None
        stories = self.stage.course.stories
        if stories and stories.private(q, {*stories.things(self.stage.game.context.scene),
                                                 *stories.places(self.stage.game.context.scene),
                                                 *(n.lower() for t in self.talk.things.values() for n in t["names"])}):
            self.talk.question = None
            self.explanation = None
            return self.stage.render(Reply("missing"))
        # At this point neither the profile nor the current conversation
        # resolved the question. A public namesake is not a substitute.
        if introduce.uk.personal(q, reading, self.reader, self.intro.topics.terms):
            self.talk.question = None
            self.explanation = None
            return {"from": "profile", "status": "clarify", "clarify": True, "key": "",
                    "level": "none", "text": introduce.uk.CLARIFY}
        fragment = self.intro.questions.fragment(q, reading)
        if fragment and (fragment == "task" or not self.independent(q, named=True)):
            self.talk.question = None
            self.explanation = None
            return self.stage.render(Reply("unread"))
        return super().ask(q, *args, **kw)

    def ungrounded(self, q, *, commit):
        book = self.stage.course.reference
        gap = book.unresolved(q) if book else None
        return self.stage.report(gap, remember=commit) if gap else None

    def state(self):
        data = super().state()
        parts = {}
        if self.stage.turns:
            parts["scene"] = self.stage.state()
        if self.seed:
            parts["context"] = [text for text, _ in self.seed]
        return {"v": 2, "chat": data, **parts} if parts else data

    def restore(self, state):
        stage, seed = Stage(self.stage.course), ()
        if type(state) is dict and state.get("v") == 2:
            if "chat" not in state or set(state) - {"v", "chat", "scene", "context"}:
                raise ValueError("invalid conversation")
            if "scene" in state:
                stage = Stage.replay(stage.course, state["scene"])
            if "context" in state:
                seed = restore_context(stage, state["context"])
            state = state["chat"]
        super().restore(state)
        self.stage, self.topic, self.seed = stage, None, seed
        return self

    def tell(self, events):
        result = super().tell(events)
        self.stage.pause()
        self.stage.receipt = None
        self.topic, self.seed = None, ()
        return result


def hub(d, tokp, research=True, memory=DEFAULT, families=None, *, reference=REFERENCE, remember=None, clock=None):
    if memory is DEFAULT:
        folder = Path(d).resolve()
        memory = folder.with_name(folder.name + ".learning.sqlite")
    reader = Reader()
    concepts = own.concepts(os.path.join(HERE, "..", "lang", "uk", "talk-concepts.jsonl"))
    def start(kb):
        options = dict(talk=Path(d) / "talk.json", reader=reader, reference=reference)
        if remember is None:
            course = Course(**options)
        else:                                        # what a user told lasts between the talks, in this file
            import learner
            course = learner.Course(memory=remember, **({"clock": clock} if clock else {}), **options)
        state = Conversation(kb, concepts=concepts, reader=reader, weights=course.weights)
        mode = "chat"
        if research and memory is not None:
            mode = "session" if memory == ":memory:" else "journal"
        state.stage = Stage(course)
        state.intro = introduce.Introduction(reader, course.weights, mode, inventory=kb.counts)
        state.intro.questions = course.intro.questions
        state.intro.verify(state.fresh)
        if research:
            state.investigator = (Investigator(language) if memory is None
                                  else Critical(language, Journal(memory, families), reader))
        return state
    return session.Hub(lambda: KB(d, tokp), start)
def notebook(store):
    """Where the chat keeps what people told, unless another file is named."""
    return Path(store).resolve().with_name("memory.sqlite")
def words(r):                                        # what the model did -> a line for the one who talks to it
    if r is None: return "Не знаю."
    if r.get("from") in ("play", "profile", "reference"): return r["text"]
    if r.get("from") == "review": return language.review_words(r)
    if r.get("from") == "explanation": return language.explain(r["evidence"])
    if r.get("research"): return language.render(r)
    if r.get("clarify") and r.get("from") == "talk" and "of" not in r:
        return "Уточни, будь ласка, про кого або про що з нашої розмови йдеться."
    if r.get("clarify"):
        prefix = utter.clarification(r.get("issue"))
        if r.get("contrast"): return prefix + utter.contrast(r["contrast"])
        return prefix + "Про що саме: " + (" чи ".join(r["of"]) + "?" if r.get("of") else "уточни, будь ласка.")
    if "told" in r: return ("Запам'ятала." if r["told"] else MESSAGES["unable" if r.get("request") else "unread"]) + (partly(r.get("unheard", ())) if r["told"] and r.get("unread") else "")
    if r.get("cannot"): return "На це не відповім: у базі немає часу."
    if not r.get("key"): return "Цього ти мені не казав." if r.get("from") == "talk" else "Не знаю."
    return r["key"] + ("" if r.get("level") == "sure" else " (не певна)") + "." + (partly(r["unheard"]) if r.get("unheard") else "")
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--play", action="store_true", help="play in a private text scene without a store")
    refs = parser.add_mutually_exclusive_group()
    refs.add_argument("--reference", action="append", type=Path, help="use these event files instead of the bundled reference")
    refs.add_argument("--no-reference", dest="reference", action="store_const", const=())
    parser.add_argument("--user", default="me")
    parser.add_argument("--session-id", help="isolate this conversation within --user")
    if "--play" in sys.argv[1:]:
        parser.add_argument("--memory", default=None, help="keep lasting facts of --user in this file, in plain text")
    else:
        parser.add_argument("store")
        parser.add_argument("tokenizer")
        parser.add_argument("--no-research", action="store_true")
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--memory", default=DEFAULT)
        group.add_argument("--no-memory", dest="memory", action="store_const", const=None)
        lasting = parser.add_mutually_exclusive_group()
        lasting.add_argument("--remember", default=DEFAULT, help="keep what --user told between the talks in this file, in plain text (memory.sqlite beside the store)")
        lasting.add_argument("--no-remember", dest="remember", action="store_const", const=None)
    parser.add_argument("lines", nargs="*")
    args = parser.parse_intermixed_args()
    reference = REFERENCE if args.reference is None else args.reference
    if args.play:
        import playroom
        if args.memory:
            import learner
            H = learner.hub(reference=reference, memory=args.memory)
        else:
            H = playroom.hub(reference=reference)
    else:
        H = hub(args.store, args.tokenizer, research=not args.no_research, memory=args.memory,
                reference=reference, remember=notebook(args.store) if args.remember is DEFAULT else args.remember)
    try:
        for line in args.lines or sys.stdin:
            line = line.strip()
            if not line: break
            print(f"> {line}\n  {words(H.hear(args.user, line, session_id=args.session_id))}", flush=True)
    finally:
        H.close()
