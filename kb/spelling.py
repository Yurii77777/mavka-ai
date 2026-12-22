"""A misspelled word is found by one rule, with no list of mistakes.

A word that neither the dictionary nor the person's own memory has may be a
known word with a letter lost, added, changed or two letters swapped. What
such words are is counted, not listed. Which of them was meant is decided by
understanding: the sentence with it must be read. When two words make sense
the person chooses, and more than two are no evidence of a mistake. The
person is always asked, and the answer is kept for that person.
"""
from itertools import islice, product

SHORT = 4           # a shorter word has too many neighbours to tell a mistake from a new word
TWICE = 8           # the shortest word looked for at two mistakes: shorter ones lie too close to each other
TRIALS = 8          # how many repaired sentences are read

SCHEMA = """
create table if not exists spelling(
    owner text not null, wrong text not null, meant text not null, agreed integer not null,
    primary key(owner, wrong, meant));
"""


def edits(word, alphabet):
    """Every string one mistake away from the word."""
    cuts = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    out = {a + b[1:] for a, b in cuts if b}
    out |= {a + b[1] + b[0] + b[2:] for a, b in cuts if len(b) > 1}
    out |= {a + c + b[1:] for a, b in cuts if b for c in alphabet}
    out |= {a + c + b for a, b in cuts for c in alphabet}
    out.discard(word)
    return out


def neighbours(word, alphabet, known, rank):
    """The known words at one mistake, then at two -> lists, the most used words first."""
    near = edits(word, alphabet)
    yield sorted(filter(known, near), key=lambda w: (rank(w), w))
    if len(word) >= TWICE:
        far = {w for n in near for w in edits(n, alphabet)} - near - {word}
        yield sorted(filter(known, far), key=lambda w: (rank(w), w))


def repair(words, levels, understood, same):
    """What may be meant -> one or two choices {wrong: meant}, the likeliest first, or ().

    `levels` gives for a word its neighbours by distance. One word of the
    sentence may be left as it is: it may be new, not wrong.
    """
    near = {w: levels(w) for w in words}
    for _ in range(2):
        options = [[None, *next(near[w], ())][:TRIALS + 1] for w in words]
        tries = sorted(product(*(range(len(o)) for o in options)), key=lambda t: (sum(t), t))[1:]
        found = []
        for t in islice(tries, TRIALS):
            fix = {w: o[i] for w, o, i in zip(words, options, t) if i}
            if understood(fix):
                # A fuller repair of the first choice or another form of its word is no new choice.
                if all(any(w in f and not same(f[w], m) for w, m in fix.items()) for f in found):
                    found.append(fix)
        if found:
            return tuple(found) if len(found) <= 2 else ()
    return ()


class Spelling:
    def __init__(self, db, owner):
        self.db, self.owner = db, owner

    def keep(self, fix, agreed):
        with self.db:
            for wrong, meant in fix.items():
                self.db.execute("insert into spelling values(?,?,?,?) on conflict(owner,wrong,meant) "
                                "do update set agreed=excluded.agreed", (self.owner, wrong, meant, int(agreed)))

    def meant(self, wrong):
        row = self.db.execute("select meant from spelling where owner=? and wrong=? and agreed", (self.owner, wrong)).fetchone()
        return row[0] if row else None

    def refused(self, wrong):
        return {m for m, in self.db.execute("select meant from spelling where owner=? and wrong=? and not agreed",
                                            (self.owner, wrong))}
