"""What one person told, kept on disk for that person alone.

A trace records who said a fact, in which words and when. Repetition and
recall make a trace last longer. They never make the fact true: a trace is
testimony of its owner, and no other owner or shared store reads it.
Nothing is deleted by time or by a correction. A weak trace is recalled with
doubt, a corrected one stays in the history as retired.
"""
import json
import os
import sqlite3
from collections import Counter
from typing import NamedTuple

import forms
import spelling

VERSION = 8
APPLICATION = 0x4d564b52

SCHEMA = """
create table if not exists trace(
    id integer primary key autoincrement, owner text not null,
    relation text not null, subject text not null, value text not null,
    said text not null, mentions text not null,
    first real not null, last real not null, span real not null,
    told integer not null default 1, recalled integer not null default 0,
    checked text, retired real, reason text, confirmed integer not null default 0, world text, origin text);
drop index if exists live_trace;
create unique index if not exists live_value on trace(owner, relation, subject, value) where retired is null;
create index if not exists subject_trace on trace(owner, subject);
create index if not exists said_trace on trace(subject, relation) where retired is null;
drop table if exists talk;
drop table if exists heard;
create table if not exists wonder(
    owner text not null, subject text not null, relation text not null,
    since real not null, asked real, primary key(owner, subject, relation));
"""

FIELDS = "id,relation,subject,value,said,mentions,first,last,span,told,recalled,checked,confirmed,world,origin"

# The one rule of what counts. A saying is of the real world when it is live, when no proof of the
# references stands against it and when it was not said of a game. It is a voice for other people
# when, besides, the person said it unasked: a yes to her own proposal is her thought, not a witness.
REAL = "retired is null and (checked is null or checked<>'differs') and world is null"
VOICE = REAL + " and origin is null"


class Policy(NamedTuple):
    """Parameters of forgetting, declared by the teacher. Seconds and shares."""
    span: float   # the time after which an unrepeated trace is half as strong
    gain: float   # how much a fully forgotten trace grows when it is refreshed
    firm: float   # the least strength recalled without doubt
    voices: int = 2   # how many people must say the same before it is told to another person
    idle: float = 60.  # seconds of quiet after which the memory is worked on
    examples: int = 2  # how many things alike must have a value before she proposes it for another
    trials: int = 3    # how many of her readings of a new form a person confirms before she stops asking

    @classmethod
    def read(cls, path):
        with open(path, encoding="utf-8") as source:
            row = json.load(source)
        policy = cls(float(row["half_life_hours"]) * 3600, float(row["gain"]), float(row["firm"]), row["voices"],
                     float(row["idle_seconds"]), row["examples"], row["trials"])
        if not (policy.span > 0 and policy.gain >= 0 and 0 < policy.firm < 1
                and type(policy.voices) is int and policy.voices >= 2
                and policy.idle > 0 and type(policy.examples) is int and policy.examples >= 1
                and type(policy.trials) is int and policy.trials >= 1):
            raise ValueError("invalid memory policy")
        return policy


class Common(NamedTuple):
    """What several people told alike. It has no single owner and no words of one person."""
    relation: str
    subject: str
    value: str
    voices: int
    first: float


class Trace(NamedTuple):
    id: int
    relation: str
    subject: str
    value: str
    said: str
    mentions: str
    first: float
    last: float
    span: float
    told: int
    recalled: int
    checked: str | None
    confirmed: int
    world: str | None = None     # play: said of an imagined world; real: said of the real one against a proof
    origin: str | None = None    # agreed: the person said yes to a value that she proposed

    @property
    def real(self):
        """Is it a saying of the real world with no proof against it? The same rule as REAL."""
        return self.checked != "differs" and not self.world

    def strength(self, now):
        return 2. ** (-max(0., now - self.last) / self.span)


def owner(user):
    # One person across conversations. The caller supplies an authenticated id.
    if type(user) is tuple and len(user) == 2:
        user = user[0]
    if type(user) not in (str, int):
        raise TypeError("invalid memory owner")
    return json.dumps(user, ensure_ascii=False)


def gap(known, askable, experience):
    """The property most often known of other things and missing here.

    Ties keep the order in which the lessons teach the questions.
    """
    missing = [r for r in askable if r not in known]
    return max(missing, key=lambda r: (experience.get(r, 0), -askable.index(r)), default=None)


def agreed(rivals, voices):
    """A value counts when enough people tell it and no other value has as many voices."""
    return rivals[0].voices >= voices and (len(rivals) == 1 or rivals[1].voices < rivals[0].voices)


class Notebook:
    def __init__(self, path, policy, many=()):
        # A relation of several values: a thing keeps every told value of it, and each value has its own voices.
        self.many = frozenset(many)
        if str(path) != ":memory:":
            os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
        self.policy = policy
        self.db = sqlite3.connect(path, timeout=2)
        try:
            app = self.db.execute("pragma application_id").fetchone()[0]
            if app != APPLICATION and (app or self.db.execute("select 1 from sqlite_master").fetchone()):
                raise ValueError("not a Mavka memory notebook")
            if not 0 <= self.db.execute("pragma user_version").fetchone()[0] <= VERSION:
                raise ValueError("unsupported memory version")
            columns = {row[1] for row in self.db.execute("pragma table_info(trace)")}
            # A notebook of the first version has no count of confirmations,
            # and older ones do not tell the imagined world from the real one.
            for column, kind in (("confirmed", "integer not null default 0"), ("world", "text"), ("origin", "text")):
                if columns and column not in columns:
                    self.db.execute(f"alter table trace add column {column} {kind}")
            self.db.executescript("begin immediate;\n" + SCHEMA + forms.SCHEMA + spelling.SCHEMA +
                                  f"pragma application_id={APPLICATION}; pragma user_version={VERSION}; commit;")
        except BaseException:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    @property
    def forms(self):
        return forms.Forms(self.db)

    def memory(self, user):
        return Memory(self, owner(user))

    def votes(self, subjects=None, apart=None):
        """(relation, subject) -> the told values, the most voices first.

        One voice is one person, however often that person repeats. A saying
        that the references contradict, a saying of a game and a yes to her
        own proposal are no voices.
        """
        where, values = "", []
        if subjects is not None:
            subjects = list(dict.fromkeys(subjects))
            if not subjects:
                return {}
            where += f" and subject in ({','.join('?' * len(subjects))})"
            values += subjects
        if apart is not None:
            where += " and owner<>?"
            values.append(apart)
        found = {}
        for relation, subject, value, voices, first in self.db.execute(
                "select relation, subject, value, count(distinct owner), min(first) from trace "
                f"where {VOICE}" + where +
                " group by relation, subject, value order by relation, subject, count(distinct owner) desc, value",
                values):
            found.setdefault((relation, subject), []).append(Common(relation, subject, value, voices, first))
        return found

    def settled(self, rivals):
        """The values of one property that count as told by people."""
        if rivals[0].relation in self.many:
            return [c for c in rivals if c.voices >= self.policy.voices]
        return rivals[:1] if agreed(rivals, self.policy.voices) else []

    def agreed(self):
        """What enough people told alike, of everything told."""
        return [c for rivals in self.votes().values() for c in self.settled(rivals)]

    def owners(self):
        return [Memory(self, o) for o, in self.db.execute("select distinct owner from trace order by owner")]


class Memory:
    def __init__(self, notebook, owner):
        self.book = notebook
        self.policy = notebook.policy
        self.db = notebook.db
        self.owner = owner

    def _live(self, relation, subject):
        row = self.db.execute(f"select {FIELDS} from trace where owner=? and relation=? and subject=? "
                              "and retired is null", (self.owner, relation, subject)).fetchone()
        return Trace(*row) if row else None

    def _refresh(self, trace, now, column):
        # A trace recalled while still strong gains little. Spaced use gains most.
        span = trace.span * (1 + self.policy.gain * (1 - trace.strength(now)))
        self.db.execute(f"update trace set last=?, span=?, {column}={column}+1 where id=?",
                        (max(now, trace.last), span, trace.id))

    def known(self, subject):
        """Has this person ever spoken of the subject, even in a retired trace?"""
        return self.db.execute("select 1 from trace where owner=? and subject=? limit 1",
                               (self.owner, subject)).fetchone() is not None

    def learn(self, relation, subject, value, said, mentions, now, origin=None):
        """Keep one saying -> new, repeated or revised. The old value is retired, never erased.

        The origin tells a yes to her own proposal from a saying of the person.
        A person who later says the same unasked makes it a saying of their own.
        """
        with self.db:
            several = relation in self.book.many
            before = (next((t for t in self.values(relation, subject) if t.value == value), None) if several
                      else self._live(relation, subject))
            self.db.execute("delete from wonder where owner=? and subject=? and relation=?",
                            (self.owner, subject, relation))
            if before and before.value == value:
                self._refresh(before, now, "told")
                if before.origin and not origin:
                    self.db.execute("update trace set origin=null, said=?, mentions=? where id=?",
                                    (said, json.dumps(mentions, ensure_ascii=False), before.id))
                return "repeated"
            if before:
                self.db.execute("update trace set retired=?, reason='revised' where id=?", (now, before.id))
            self.db.execute("insert into trace(owner,relation,subject,value,said,mentions,first,last,span,origin) "
                            "values(?,?,?,?,?,?,?,?,?,?)", (self.owner, relation, subject, value, said,
                                                            json.dumps(mentions, ensure_ascii=False),
                                                            now, now, self.policy.span, origin))
            return "revised" if before else "new"

    def deny(self, relation, subject, value, now):
        """Take a value back -> was a live saying retired. A refusal of a value never said is kept too."""
        with self.db:
            retired = bool(self.db.execute(
                "update trace set retired=?, reason='denied' where owner=? and relation=? and subject=? "
                "and value=? and retired is null", (now, self.owner, relation, subject, value)).rowcount)
            if not retired and not self.refused(relation, subject, value):
                self.db.execute("insert into trace(owner,relation,subject,value,said,mentions,first,last,span,told,"
                                "retired,reason) values(?,?,?,?,'','[]',?,?,?,0,?,'denied')",
                                (self.owner, relation, subject, value, now, now, self.policy.span, now))
            return retired

    def refused(self, relation, subject, value):
        """Did the owner take this value back, and not say it again since?"""
        row = self.db.execute(
            "select max(case when retired is null then 1 else 0 end), max(case when reason='denied' then 1 else 0 end) "
            "from trace where owner=? and relation=? and subject=? and value=?",
            (self.owner, relation, subject, value)).fetchone()
        return bool(row[1]) and not row[0]

    def about(self, subjects):
        """Live traces of these subjects, oldest first."""
        subjects = list(dict.fromkeys(subjects))
        if not subjects:
            return []
        marks = ",".join("?" * len(subjects))
        return [Trace(*row) for row in self.db.execute(
            f"select {FIELDS} from trace where owner=? and retired is null and subject in ({marks}) "
            "order by id", (self.owner, *subjects))]

    def all(self):
        return [Trace(*row) for row in self.db.execute(
            f"select {FIELDS} from trace where owner=? and retired is null order by id", (self.owner,))]

    def recall(self, trace, now):
        with self.db:
            self._refresh(trace, now, "recalled")

    def confirm(self, trace, now):
        """The owner agreed with an answer that used the trace."""
        with self.db:
            self._refresh(trace, now, "confirmed")

    def experience(self, apart=None):
        """How often each property is known, apart from one subject."""
        return Counter(r for r, in self.db.execute(
            "select relation from trace where owner=? and retired is null and subject is not ?",
            (self.owner, apart)))

    def wonder(self, subject, relation, now):
        with self.db:
            self.db.execute("insert or ignore into wonder(owner,subject,relation,since) values(?,?,?,?)",
                            (self.owner, subject, relation, now))

    def wondering(self, subjects):
        """The oldest open question not yet asked about one of these subjects."""
        subjects = list(dict.fromkeys(subjects))
        if not subjects:
            return None
        marks = ",".join("?" * len(subjects))
        return self.db.execute(
            f"select subject, relation from wonder where owner=? and asked is null and subject in ({marks}) "
            "order by since, subject, relation limit 1", (self.owner, *subjects)).fetchone()

    def asked(self, subject, relation, now):
        with self.db:
            self.db.execute("insert into wonder(owner,subject,relation,since,asked) values(?,?,?,?,?) "
                            "on conflict(owner,subject,relation) do update set asked=excluded.asked",
                            (self.owner, subject, relation, now, now))

    def check(self, trace, verdict):
        with self.db:
            self.db.execute("update trace set checked=? where id=?", (verdict, trace.id))

    def world(self, trace, world):
        with self.db:
            self.db.execute("update trace set world=? where id=? and owner=?", (world, trace.id, self.owner))

    def common(self, subjects):
        """What enough other people told alike about these subjects.

        The owner's own live or retired saying comes first and is not
        replaced: of the property, or of the very value when the property
        takes several.
        """
        mine = self._mine(subjects)
        pairs = {row[:2] for row in mine}
        return [c for key, rivals in self.book.votes(subjects, self.owner).items()
                for c in self.book.settled(rivals)
                if (tuple(c[:3]) not in mine if key[0] in self.book.many else key not in pairs)]

    def disputed(self, subjects):
        """The properties of these subjects that other people told differently, with no agreement."""
        pairs = {row[:2] for row in self._mine(subjects)}
        return [key for key, rivals in self.book.votes(subjects, self.owner).items()
                if key not in pairs and key[0] not in self.book.many
                and len(rivals) > 1 and not agreed(rivals, self.policy.voices)]

    def _mine(self, subjects):
        subjects = list(dict.fromkeys(subjects))
        marks = ",".join("?" * len(subjects))
        return set(self.db.execute(
            f"select relation, subject, value from trace where owner=? and subject in ({marks})",
            (self.owner, *subjects)))

    def values(self, relation, subject):
        """The owner's live sayings of one property of a thing, oldest first."""
        return [Trace(*row) for row in self.db.execute(
            f"select {FIELDS} from trace where owner=? and relation=? and subject=? and retired is null order by id",
            (self.owner, relation, subject))]

    def guess(self, relation, subject):
        """A value of the property that the things alike have -> the value, or None.

        Things are alike when they share a told property with the subject.
        A value is proposed when enough of them have it, and more than half
        of those whose values of the property are known. Only what this
        person told of the real world, and what people told alike, is counted.
        """
        def told(thing):
            return ({(t.relation, t.value) for t in self.about([thing]) if t.real}
                    | {(c.relation, c.value) for c in self.common([thing])})
        mine = told(subject)
        have = {v for r, v in mine if r == relation}
        best = None
        for shared in sorted(p for p in mine if p[0] != relation):
            values = [{v for r, v in told(other) if r == relation}
                      for other in self.holders(*shared) if other != subject]
            values = [v for v in values if v]
            for value in sorted(set().union(*values) - have):
                support = sum(value in v for v in values)
                if (support >= self.policy.examples and 2 * support > len(values)
                        and not self.refused(relation, subject, value)):
                    rank = (-support, -support / len(values), value)
                    best = min(best, rank) if best else rank
        return best[2] if best else None

    def holders(self, relation, value):
        """The things that have this value: by the owner's live sayings, then by what people told alike."""
        own = [s for s, in self.db.execute(
            f"select subject from trace where owner=? and relation=? and value=? and {REAL} order by id",
            (self.owner, relation, value))]
        others = [s for s, in self.db.execute(
            f"select distinct subject from trace where owner<>? and relation=? and value=? and {VOICE} "
            "order by subject", (self.owner, relation, value))]
        told = [c.subject for c in self.common(others) if c.relation == relation and c.value == value]
        return list(dict.fromkeys(own + told))

    @property
    def spelling(self):
        return spelling.Spelling(self.db, self.owner)

    def words(self):
        """The names of the things this person ever told of."""
        return {s for s, in self.db.execute("select distinct subject from trace where owner=?", (self.owner,))}

    def forget(self):
        with self.db:
            for table in ("trace", "wonder", "spelling"):
                self.db.execute(f"delete from {table} where owner=?", (self.owner,))
        self.book.forms.forget(self.owner)

    def inspect(self, now):
        history = [dict(zip(("relation", "subject", "value", "said", "first", "retired", "reason"), row))
                   for row in self.db.execute(
                       "select relation,subject,value,said,first,retired,reason from trace "
                       "where owner=? and retired is not null order by id", (self.owner,))]
        live = [dict(t._asdict(), strength=round(t.strength(now), 4),
                     firm=t.strength(now) >= self.policy.firm) for t in self.all()]
        for row in live:
            del row["mentions"]
        questions = [dict(subject=s, relation=r, asked=a is not None) for s, r, a in self.db.execute(
            "select subject, relation, asked from wonder where owner=? order by since, subject, relation",
            (self.owner,))]
        return dict(traces=live, retired=history, questions=questions)


def rest(memory, askable, now, verify=None, usual=None):
    """Work done while nobody talks: note the gaps and compare with the references.

    A verdict of the references is kept beside the trace. It changes neither
    the trace nor any shared knowledge. Without the references nothing is
    compared, and the verdicts of an earlier comparison stay as they are.
    """
    traces = memory.all()
    known = {}
    for t in traces:
        known.setdefault(t.subject, set()).add(t.relation)
    queued = 0
    for subject, relations in known.items():
        relation = gap(relations, askable, memory.experience(subject) + (usual or Counter()))
        if relation and not memory.db.execute(
                "select 1 from wonder where owner=? and subject=? and relation=?",
                (memory.owner, subject, relation)).fetchone():
            memory.wonder(subject, relation, now)
            queued += 1
    verdicts = Counter()
    if verify:
        for t in traces:
            verdict = verify(t)
            if verdict != t.checked:
                memory.check(t, verdict)
            verdicts[verdict] += 1
    return dict(traces=len(traces), subjects=len(known), questions=queued,
                weak=sum(t.strength(now) < memory.policy.firm for t in traces),
                verdicts={k: v for k, v in verdicts.items() if k})
