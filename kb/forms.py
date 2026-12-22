"""Ways of saying that she could not read, kept in quarantine.

A person says a sentence that no reader takes, then says the same thought in
a way she reads, and agrees that it is the same. The unread sentence and the
read meaning give a form: which word stands for which part of the meaning,
and which words hold the sentence together. A form is evidence about the
language, not about the world. Nothing here changes any reader of the
lessons. A sentence that none of them took may be tried with a form, and the
person is asked whether it was understood right.
The words of a person are not kept, only one example as the reader coded it.
"""
import hashlib
import json

from alignment import Alignment, bind

LIMIT = 1000        # forms a notebook holds; a new one is refused beyond it
WORDS = 12          # the longest sentence taken as a form
BATCH = 50          # forms judged in one sleep

SCHEMA = """
create table if not exists form(
    id integer primary key autoincrement, key text unique not null, construction text not null,
    frame text not null, pattern text not null, example text not null, first real not null,
    status text, judged integer not null default 0);
create table if not exists form_vote(
    form integer not null, owner text not null, filling text not null, at real not null,
    primary key(form, owner));
create table if not exists form_trial(
    form integer not null, owner text not null, filling text not null, at real not null,
    primary key(form, owner, filling));
create table if not exists form_refusal(
    form integer not null, owner text not null, at real not null, primary key(form, owner));
create index if not exists form_construction on form(construction);
"""


def thaw(x):
    return tuple(thaw(i) for i in x) if isinstance(x, list) else x


def digest(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:24]


def shape(pattern):
    """A pattern without the words that fill its roles -> its tokens: a role with its grammar, or an anchor."""
    tokens = []
    for slot, word in zip(pattern.slots, pattern.words):
        if slot is None:
            tokens.append({"anchor": sorted([[repr(k), list(tag)] for k, tag, _ in word])})
        else:
            tokens.append({"role": slot, "tags": sorted({tuple(tag) for k, tag, _ in word if k == pattern.frame[slot]})})
    return tokens


def pair(words, frame):
    """The one way the meaning lies on the unread words -> a pattern, or None."""
    if not 0 < len(words) <= WORDS:
        return None
    try:
        found = list(bind(words, frame))
    except ValueError:
        return None
    # Every part of the meaning must be said, and in one place only.
    said = sum(v not in ("?", "_") for v in frame[2:])
    return found[0] if len(found) == 1 and sum(s is not None for s in found[0].slots) == said else None


class Forms:
    def __init__(self, db):
        self.db = db

    def vote(self, owner, pattern, now):
        """One person agreed that the sentence says the meaning -> was the vote counted."""
        tokens, frame = shape(pattern), pattern.frame
        meaning = [frame[0], frame[1], [None if v in ("?", "_") else i for i, v in enumerate(frame[2:], 2)]]
        key, construction = digest([meaning, tokens]), digest(tokens)
        filling = digest([frame[s] for s in pattern.slots if s is not None])
        with self.db:
            row = self.db.execute("select id from form where key=?", (key,)).fetchone()
            if row is None:
                if self.db.execute("select count(*) from form").fetchone()[0] >= LIMIT:
                    return False
                example = json.dumps([[list(map(list, [(k, tag, cost) for k, tag, cost in word])) for word in pattern.words],
                                      list(frame)], ensure_ascii=False)
                row = (self.db.execute(
                    "insert into form(key,construction,frame,pattern,example,first) values(?,?,?,?,?,?)",
                    (key, construction, json.dumps(meaning), json.dumps(tokens, ensure_ascii=False), example, now)).lastrowid,)
            self.db.execute("insert into form_vote(form,owner,filling,at) values(?,?,?,?) "
                            "on conflict(form,owner) do update set filling=excluded.filling, at=excluded.at",
                            (row[0], owner, filling, now))
            self.db.execute("delete from form_refusal where form=? and owner=?", (row[0], owner))
            self.db.execute("update form set judged=0 where construction=?", (construction,))
        return True

    def read(self, owner, words):
        """What the gathered forms make of a sentence that no reader took -> (form, frame), or None.

        A ready form is tried with everybody, a waiting one only with a person who taught it, and none
        with a person who refused it. Two meanings of one sentence are no reading.
        """
        rows = self.db.execute(
            "select id, example from form f where (status='ready' or status='waiting' and exists "
            "(select 1 from form_vote v where v.form=f.id and v.owner=?)) and not exists "
            "(select 1 from form_refusal r where r.form=f.id and r.owner=?) order by id", (owner, owner)).fetchall()
        lessons = [(form, thaw(json.loads(example))) for form, example in rows]
        lessons = [(form, lesson) for form, lesson in lessons if len(lesson[0]) == len(words)]
        found = Alignment([lesson for _, lesson in lessons], transfer=False).read(words)
        return (lessons[found[0].lesson][0], found[0].frame) if len(found) == 1 else None

    def trials(self, owner, form):
        """With how many different fillings this person said yes to her reading of the form."""
        return self.db.execute("select count(*) from form_trial where form=? and owner=?", (form, owner)).fetchone()[0]

    def confirm(self, owner, form, frame, now):
        """Her reading was right. The reading was her thought, so the yes is no vote for the form."""
        with self.db:
            self.db.execute("insert or ignore into form_trial(form,owner,filling,at) values(?,?,?,?)",
                            (form, owner, digest(list(frame[2:])), now))

    def refuse(self, owner, form, now):
        """Her reading was wrong: the person's vote and trials are taken back, and the refusal counts against it."""
        with self.db:
            for table in ("form_vote", "form_trial"):
                self.db.execute(f"delete from {table} where form=? and owner=?", (form, owner))
            self.db.execute("insert or replace into form_refusal(form,owner,at) values(?,?,?)", (form, owner, now))
            self.db.execute("update form set judged=0 where construction=(select construction from form where id=?)",
                            (form,))

    def forget(self, owner):
        with self.db:
            self.db.execute("update form set judged=0 where construction in (select f.construction from form f "
                            "where exists (select 1 from form_vote v where v.form=f.id and v.owner=?) or exists "
                            "(select 1 from form_refusal r where r.form=f.id and r.owner=?))", (owner, owner))
            for table in ("form_vote", "form_trial", "form_refusal"):
                self.db.execute(f"delete from {table} where owner=?", (owner,))
            self.db.execute("delete from form where id not in (select form from form_vote)")
            for table in ("form_trial", "form_refusal"):
                self.db.execute(f"delete from {table} where form not in (select id from form)")

    def judge(self, voices, old):
        """Look at the forms not judged yet -> how many were looked at.

        ready     enough people agreed (less those who refused her reading), with different words in the roles, the form reads its own
                  example, no other meaning was given to the same construction, and it reads no
                  sentence of the old lessons
        waiting   not enough people or not enough different words yet
        conflict  people gave another meaning to the same construction
        overlaps  it reads a sentence that an old lesson already teaches
        broken    it does not read its own example
        Only a ready or a waiting form is ever tried: see read.
        """
        rows = self.db.execute("select id, construction, frame, example from form where not judged "
                               "order by id limit ?", (BATCH,)).fetchall()
        for form, construction, meaning, example in rows:
            words, frame = thaw(json.loads(example))
            people, fillings = self.db.execute(
                "select count(*), count(distinct filling) from form_vote where form=?", (form,)).fetchone()
            people -= self.db.execute("select count(*) from form_refusal where form=?", (form,)).fetchone()[0]
            rivals = self.db.execute(
                "select count(*) from form f where f.construction=? and f.frame<>? and exists "
                "(select 1 from form_vote v where v.form=f.id)", (construction, meaning)).fetchone()[0]
            try:
                alone = Alignment([(words, frame)], transfer=False)
                reads = {m.frame for m in alone.read(words)} == {frame}
                overlaps = any(alone.read(sentence) for sentence in old)
            except ValueError:
                reads, overlaps = False, False
            status = ("broken" if not reads else "conflict" if rivals else "overlaps" if overlaps
                      else "ready" if people >= voices and fillings >= 2 else "waiting")
            with self.db:
                self.db.execute("update form set status=?, judged=1 where id=?", (status, form))
        return len(rows)

    def all(self):
        return [dict(id=i, frame=json.loads(f), pattern=json.loads(p), status=s, people=n, fillings=k)
                for i, f, p, s, n, k in self.db.execute(
                    "select f.id, f.frame, f.pattern, f.status, count(v.owner), count(distinct v.filling) "
                    "from form f left join form_vote v on v.form=f.id group by f.id order by f.id")]
