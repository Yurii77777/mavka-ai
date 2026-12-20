"""Work on the lasting memory while nobody talks: note the gaps, compare with the references.

usage: python3 -I teacher/sleep.py NOTEBOOK     one line of JSON for every person
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import learner
import remember


def verifier(course):
    """Ask the references her own question about a remembered fact."""
    book, reader = course.reference, course.uk.reader
    def lemmas(text):
        return {lemma for word in text.split() for lemma, *_ in reader.word(word, False)} | {text.casefold()}
    def verify(trace):
        if book is None or trace.subject.startswith("@"):
            return None
        question = course.voice.express((trace.relation, trace.subject, "?"), ask=True)
        reading = book.read(question + "?")
        if reading is None or reading.status != "answer" or not reading.values:
            return None
        return "agrees" if any(lemmas(trace.value) & lemmas(v) for v in reading.values) else "differs"
    return verify


def sleep(course, now=None):
    now = course.clock() if now is None else now
    verify = verifier(course)
    return {m.owner: remember.rest(m, course.askable, now, verify, course.usual)
            for m in course.notebook.owners()}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    course = learner.Course(memory=sys.argv[1])
    try:
        for owner, report in sleep(course).items():
            print(json.dumps({"owner": json.loads(owner), **report}, ensure_ascii=False))
    finally:
        course.close()
