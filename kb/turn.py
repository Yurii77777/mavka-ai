"""Reuse pure reads only for the duration of a single synchronous turn."""
from contextvars import ContextVar
from functools import wraps
import sqlite3


_active = ContextVar("mavka_turn", default=None)


def scoped(fn):
    @wraps(fn)
    def run(*args, **kwargs):
        if _active.get() is not None:  # hear() can call ask() on the same turn
            return fn(*args, **kwargs)
        memo = {}
        token = _active.set(memo)
        try:
            return fn(*args, **kwargs)
        finally:
            memo.clear()
            _active.reset(token)
    return run


def reuse(clone=list, *, connection=None):
    """Only cache successful calls. Give each caller a private copy of mutable results."""
    def decorate(fn):
        @wraps(fn)
        def read(owner, *args, **kwargs):
            memo = _active.get()
            if memo is None:
                return fn(owner, *args, **kwargs)
            stamp = None
            if connection is not None:
                db = connection(owner)
                if db.in_transaction:
                    return fn(owner, *args, **kwargs)
                try:
                    version = db.execute("pragma data_version").fetchone()
                except sqlite3.Error:
                    version = None
                if not version:  # A disabled pragma must not disable the actual query.
                    return fn(owner, *args, **kwargs)
                stamp = db, db.total_changes, version[0]
            key = fn, owner, args, tuple(kwargs.items()), stamp
            if key not in memo:
                memo[key] = fn(owner, *args, **kwargs)
            return clone(memo[key])
        return read
    return decorate
