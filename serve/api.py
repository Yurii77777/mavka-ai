"""The chat with Мавка over HTTP, for the applications of one owner (a Telegram bot, a site).

An application says who speaks (user) and in which talk (session); it needs to keep nothing else.
The lines of a talk are kept here, so a restart does not lose its scene (teacher/chat.py).
The model lives in one thread: turns are answered one after another, in the order they come.

    GET  /health                                          is she ready; no key needed
    POST /v1/chat    {"user", "text", "session"?, "id"?}  -> {"reply"}; the same id again is no new turn
    POST /v1/end     {"user", "session"?}                 the talk is over; what was told of the world stays
    POST /v1/forget  {"user"}                             everything this person ever said is deleted

Every POST needs the header "Authorization: Bearer <MAVKA_API_KEY>".
usage: MAVKA_API_KEY=... python3 -I serve/api.py          the settings are environment variables, see docs/deploy.md
"""
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import hmac
import json
import os
import signal
import sqlite3
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "teacher"))

LONGEST = 1024          # bytes of one line: the scene takes no more (teacher/playroom.py, MAX_BYTES)
BODY = 16384            # bytes of one request
NAME = 128              # characters of a user, a session or an id
MOST, KEPT = 120, 60    # a talk of MOST lines is cut to its last KEPT: a scene has a limit of turns, and a replay takes time
ACTIVE = 200            # people whose talks are held open at once; the others are replayed when they return
WAITING = 32            # turns that may wait for the model
STUCK = 120.            # seconds of one turn after which she is no longer healthy


class Busy(Exception):
    """Too many turns wait already."""


class Talks:
    """The lines of every talk and the replies to them, in one file."""

    def __init__(self, path):
        if str(path) != ":memory:":
            os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
        self.db = sqlite3.connect(path, check_same_thread=False)        # used under the lock of Service only
        self.db.execute("pragma secure_delete=on")
        self.db.execute("create table if not exists line(id integer primary key, user text not null, "
                        "session text not null, said text not null, reply text not null, message text, "
                        "unique(user, session, message))")

    def lines(self, user, session):
        return [s for s, in self.db.execute("select said from line where user=? and session=? order by id",
                                            (user, session))]

    def answered(self, user, session, message):
        row = message and self.db.execute("select reply from line where user=? and session=? and message=?",
                                          (user, session, message)).fetchone()
        return row[0] if row else None

    def add(self, user, session, said, reply, message):
        with self.db:
            self.db.execute("insert into line(user, session, said, reply, message) values(?,?,?,?,?)",
                            (user, session, said, reply, message))
            if self.db.execute("select count(*) from line where user=? and session=?",
                               (user, session)).fetchone()[0] >= MOST:
                self.db.execute("delete from line where user=? and session=? and id not in (select id from line "
                                "where user=? and session=? order by id desc limit ?)",
                                (user, session, user, session, KEPT))

    def sessions(self, user):
        return [s for s, in self.db.execute("select distinct session from line where user=?", (user,))]

    def end(self, user, session):
        with self.db:
            self.db.execute("delete from line where user=? and session=?", (user, session))

    def close(self):
        self.db.close()


class Service:
    """One model for all: a turn waits for the turns before it."""

    def __init__(self, hub, talks):
        from chat import Chat
        self.make = lambda user: Chat(hub, user)
        self.hub, self.talks = hub, talks
        self.people = OrderedDict()                 # user -> Chat, the last to speak at the end
        self.turn, self.count = threading.Lock(), threading.Lock()
        self.waiting, self.since = 0, None

    def alone(self, work):
        with self.count:
            if self.waiting >= WAITING:
                raise Busy
            self.waiting += 1
        try:
            with self.turn:
                self.since = time.monotonic()
                try:
                    return work()
                finally:
                    self.since = None
        finally:
            with self.count:
                self.waiting -= 1

    @property
    def healthy(self):
        since = self.since
        return since is None or time.monotonic() - since < STUCK

    def chat(self, user, text, session, message=None):
        def work():
            reply = self.talks.answered(user, session, message)
            if reply is not None:
                return reply
            person = self.people.pop(user, None) or self.make(user)
            reply = person.reply(session, self.talks.lines(user, session) + [text])
            self.people[user] = person
            while len(self.people) > ACTIVE:
                self.people.popitem(last=False)
            self.talks.add(user, session, text, reply, message)
            return reply
        return self.alone(work)

    def over(self, user, session):
        self.hub.forget(user, session_id=session)
        self.talks.end(user, session)
        if user in self.people:
            self.people[user].talks.pop(session, None)

    def end(self, user, session):
        self.alone(lambda: self.over(user, session))

    def forget(self, user):
        def work():
            for session in self.talks.sessions(user):
                self.over(user, session)
            self.people.pop(user, None)
            self.hub.forget(user)
        self.alone(work)


class Wrong(Exception):
    """The request cannot be answered: a status and a word for the application."""


def field(data, name, default=None):
    value = data.get(name, default)
    if value is default and default is not None:
        return value
    if type(value) is not str or not value.strip() or len(value) > NAME:
        raise Wrong(400, f"bad {name}")
    return value


def handler(service, key):
    secret = b"Bearer " + key.encode()

    class Handler(BaseHTTPRequestHandler):
        timeout = 30                                # a silent client does not hold its thread for ever
        server_version, sys_version = "mavka", ""

        def send(self, status, data):
            body = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/health":
                return self.send(404, {"error": "not found"})
            self.send(*((200, {"ok": True}) if service.healthy else (503, {"ok": False})))

        def do_POST(self):
            try:
                self.send(200, self.act())
            except Wrong as e:
                self.send(e.args[0], {"error": e.args[1]})
            except Busy:
                self.send(503, {"error": "busy"})
            except (TimeoutError, ConnectionError):
                self.close_connection = True
            except Exception as e:                  # the words of a person are never written to the log
                print(f"error: {type(e).__name__}", file=sys.stderr, flush=True)
                self.send(500, {"error": "internal"})

        def act(self):
            if not hmac.compare_digest(self.headers.get("Authorization", "").encode(), secret):
                raise Wrong(401, "bad key")
            size = self.headers.get("Content-Length", "")
            if not size.isascii() or not size.isdigit():
                raise Wrong(411, "length required")
            if int(size) > BODY:
                raise Wrong(413, "too long")
            try:
                data = json.loads(self.rfile.read(int(size)))
            except ValueError:
                raise Wrong(400, "bad json") from None
            if type(data) is not dict:
                raise Wrong(400, "bad json")
            if self.path == "/v1/chat":
                text = data.get("text")
                text = " ".join(text.split()) if type(text) is str else ""
                if not text:
                    raise Wrong(400, "bad text")
                if len(text.encode()) > LONGEST:
                    raise Wrong(413, "too long")
                message = field(data, "id") if data.get("id") is not None else None
                return {"reply": service.chat(field(data, "user"), text, field(data, "session", "main"), message)}
            if self.path == "/v1/end":
                service.end(field(data, "user"), field(data, "session", "main"))
                return {"ok": True}
            if self.path == "/v1/forget":
                service.forget(field(data, "user"))
                return {"ok": True}
            raise Wrong(404, "not found")

        def log_request(self, code="-", size="-"):
            if self.path != "/health":
                print(f"{self.command} {self.path if code != 404 else '?'} {code}", file=sys.stderr, flush=True)

        def log_message(self, form, *args):
            pass

    return Handler


def main():
    import hear
    env = os.environ
    key = env.get("MAVKA_API_KEY", "")
    if len(key) < 16:
        sys.exit("MAVKA_API_KEY must have at least 16 characters: openssl rand -hex 32")
    data = Path(env.get("MAVKA_DATA", ROOT / "data"))
    state = Path(env.get("MAVKA_STATE", ROOT / "data"))
    hub = hear.hub(str(data / "kb"), str(data / "tok.json"), memory=":memory:", remember=state / "memory.sqlite")
    talks = Talks(state / "talks.sqlite")
    service = Service(hub, talks)
    server = ThreadingHTTPServer((env.get("MAVKA_HOST", "127.0.0.1"), int(env.get("MAVKA_PORT", "8080"))),
                                 handler(service, key))
    server.daemon_threads = True
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: threading.Thread(target=server.shutdown).start())
    print(f"ready on port {server.server_port}", file=sys.stderr, flush=True)
    server.serve_forever()
    with service.turn:                              # the turn that is being answered ends first
        hub.close()
        talks.close()


if __name__ == "__main__":
    main()
