"""One ordinary chat for an application that sends the whole talk with every turn.

The person and the talk are two things. What the person told of the world
lasts in the notebook over all talks. The scene of a talk is made anew from
its lines after a restart, after a long pause or when its lines were edited:
then only the last line is heard as new.
"""
import time

import hear

PAUSE = 1500.       # the hub forgets a talk left alone for longer (kb/session.py, idle)


class Chat:
    def __init__(self, hub, user="me", *, pause=PAUSE, clock=time.monotonic):
        self.hub, self.user, self.pause, self.clock = hub, user, pause, clock
        self.talks = {}         # talk -> (the lines heard, the last reply, when)

    def reply(self, talk, lines):
        """The lines of the person so far -> her reply to the last of them."""
        if not lines:
            raise ValueError("missing user input")
        now = self.clock()
        self.talks = {k: v for k, v in self.talks.items() if now - v[2] <= self.pause}
        heard, text, _ = self.talks.pop(talk, (None, None, now))
        if heard is None or lines[:len(heard)] != heard:
            heard = lines[:-1]
            self.hub.replay(self.user, heard, session_id=talk)
        for line in lines[len(heard):]:
            text = hear.words(self.hub.hear(self.user, line, session_id=talk))
        self.talks[talk] = list(lines), text, self.clock()
        return text
