"""Use one copy of each dictionary reading per conversation turn."""
from lang.uk import utter
import turn


class Reader(utter.Reader):
    word = turn.reuse()(utter.Reader.word)
    m_all = turn.reuse()(utter.Reader.m_all)
