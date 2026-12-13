# lang - the language, apart from knowledge. The core (kb/) knows no word of any language: what it needs of one it asks
# here, and holds none of it. A language is a pack: a module lang/<name>/ that answers the questions below. Which pack
# is read is said once, where the model is started (the setting MAVKA_LANG; "uk" when nothing is said).
#
# What a pack answers (docs/lang.md says it in full):
#   stem(word) -> key                         the key a word is looked up by in the indexes of a store. A store is built
#                                             with one pack and read with the same one (STEMS names the way of the keys)
#   STOP                                      the words of a question that name nothing to look for
#   ask_kind(question) -> "year" | "num" | "place" | "name" | None       what a question asks for, by its words
#   ask_class(question) -> word | None        the noun a question asks an instance of ("яка річка ...")
#   say(question, kind, key) -> sentence | None      the answer as a sentence
#   first_form(forms, title words) -> form    the form a word is said in (the nominative), of the forms that were read
#   fold(text) -> text                        the spellings the measure of answers does not tell apart
#   SIZES                                     the words of size after a number ("тис", "млн", "мільйонів") and what each multiplies by
#   MARK                                      the name of the mark concept in the typed template (kb/typed.py)
#   T                                         the words a tool of the core prints for a person
#   ASK                                       questions a tool of the core asks to warm the model up
#
# What is NOT here: nothing about the world; no weight fitted on answers; no list of words written from examples of an
# examination. Grammar comes from the sources that say it (a dictionary, a textbook) or is a rule people learn by heart.
import os, importlib, re

QUOTED = re.compile(r"«([^«»]+)»|\"([^\"]+)\"|„([^„“”]+)[“”]|“([^“”]+)”")  # the contents of a title are not a clause of the question

_pack = None
def pack(name=None):
    global _pack
    if name is None and _pack is not None: return _pack
    p = importlib.import_module("lang." + (name or os.environ.get("MAVKA_LANG", "uk")))
    if name is None: _pack = p
    return p
