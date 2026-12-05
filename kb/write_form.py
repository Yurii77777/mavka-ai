# write_form.py - the form of a lesson of the writer: "words of the subject : the fact > the sentence".
# The teacher writes lessons in it (teacher/writer_lessons.py); the writer is asked in it (kb/write.py).
def lesson(words_subject, fact, sentence=""): return f"{' '.join(words_subject)} : {fact} > {sentence}"
