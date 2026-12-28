"""The API over a real socket with a small model in place of Мавка, the bot between two false sides, the loader."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import threading
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import api
import store
import telegram

KEY = "k" * 32


class Hub:
    """Repeats a line with its number in the talk, so a lost or a doubled turn is seen."""
    def __init__(self):
        self.talks, self.forgot, self.gate = {}, [], None

    def hear(self, user, text, *, session_id):
        if self.gate:
            self.gate.wait(10)
        if text == "break":
            raise RuntimeError("secret words")
        talk = self.talks.setdefault((user, session_id), [])
        talk.append(text)
        return {"from": "play", "text": f"{len(talk)}:{text}"}

    def replay(self, user, lines, *, session_id):
        self.talks[user, session_id] = list(lines)

    def forget(self, user, *, session_id=None):
        self.forgot.append((user, session_id))
        self.talks.pop((user, session_id), None)


class Api(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "talks.sqlite"
        self.start()

    def start(self):
        """A new process over the same file of talks."""
        self.hub, self.talks = Hub(), api.Talks(self.path)
        self.addCleanup(self.talks.close)
        self.service = api.Service(self.hub, self.talks)
        self.server = api.ThreadingHTTPServer(("127.0.0.1", 0), api.handler(self.service, KEY))
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        threading.Thread(target=self.server.serve_forever, args=(.01,), daemon=True).start()

    def call(self, path, data=None, key=KEY):
        body = data if type(data) is bytes or data is None else json.dumps(data).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{self.server.server_port}{path}", body,
                                         {"Authorization": "Bearer " + key})
        with patch("sys.stderr", io.StringIO()):
            try:
                with urllib.request.urlopen(request, timeout=10) as r:
                    return r.status, json.load(r)
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, json.load(e)

    def say(self, user, text, **more):
        return self.call("/v1/chat", {"user": user, "text": text, **more})[1].get("reply")

    def test_talks_are_apart_and_outlive_the_process(self):
        self.assertEqual(self.say("a", "one"), "1:one")
        self.assertEqual(self.say("a", " two \n words "), "2:two words")
        self.assertEqual(self.say("b", "one"), "1:one")
        self.assertEqual(self.say("a", "one", session="other"), "1:one")
        self.start()
        self.assertEqual(self.say("a", "three"), "3:three")

    def test_the_same_message_is_heard_once(self):
        self.assertEqual(self.say("a", "one", id="7"), "1:one")
        self.assertEqual(self.say("a", "one", id="7"), "1:one")
        self.start()
        self.assertEqual(self.say("a", "one", id="7"), "1:one")
        self.assertEqual(self.say("a", "one", id="8"), "2:one")
        self.assertEqual(self.say("b", "x", id="7"), "1:x")

    def test_a_long_talk_is_cut_and_goes_on(self):
        for n in range(api.MOST + 5):
            self.assertTrue(self.say("a", f"line {n}").endswith(f":line {n}"))
        self.assertLess(len(self.talks.lines("a", "main")), api.MOST)
        self.assertEqual(self.hub.talks["a", "main"], self.talks.lines("a", "main"))

    def test_the_end_of_a_talk_and_the_wish_to_be_forgotten(self):
        self.say("a", "one"), self.say("a", "one", session="other"), self.say("b", "one")
        self.assertEqual(self.call("/v1/end", {"user": "a"})[0], 200)
        self.assertEqual(self.hub.forgot, [("a", "main")])
        self.assertEqual(self.say("a", "new"), "1:new")
        self.assertEqual(self.call("/v1/forget", {"user": "a"})[0], 200)
        self.assertIn(("a", None), self.hub.forgot)
        self.assertEqual(self.talks.sessions("a"), [])
        self.assertEqual(self.say("b", "two"), "2:two")

    def test_what_is_refused(self):
        good = {"user": "a", "text": "x"}
        self.assertEqual(self.call("/v1/chat", good, key="no")[0], 401)
        self.assertEqual(self.call("/v1/forget", {"user": "a"}, key="")[0], 401)
        for bad in (b"{", b"[]", {"user": "a"}, {"text": "x"}, {**good, "text": "  "}, {**good, "user": 5},
                    {**good, "user": "u" * 200}, {**good, "session": ""}, {**good, "id": 5}):
            self.assertEqual(self.call("/v1/chat", bad)[0], 400, bad)
        self.assertEqual(self.call("/v1/chat", {**good, "text": "я" * 513})[0], 413)
        self.assertEqual(self.call("/v1/chat", b" " * (api.BODY + 1))[0], 413)
        self.assertEqual(self.call("/v1/none", good)[0], 404)
        self.assertEqual(self.call("/none")[0], 404)
        self.assertEqual(self.hub.talks, {})

    def test_a_failure_leaves_no_trace_and_the_talk_goes_on(self):
        self.say("a", "one")
        self.assertEqual(self.call("/v1/chat", {"user": "a", "text": "break"}), (500, {"error": "internal"}))
        self.assertEqual(self.say("a", "two"), "2:two")

    def test_too_many_wait_and_a_stuck_turn_is_seen(self):
        self.hub.gate = threading.Event()
        with patch.object(api, "WAITING", 1):
            first = threading.Thread(target=self.service.chat, args=("a", "one", "main"))
            first.start()
            while self.service.since is None:
                pass
            self.assertEqual(self.call("/v1/chat", {"user": "b", "text": "x"}), (503, {"error": "busy"}))
            self.assertEqual(self.call("/health")[0], 200)
            with patch.object(api, "STUCK", 0):
                self.assertEqual(self.call("/health")[0], 503)
            self.hub.gate.set()
            first.join()
        self.assertEqual(self.call("/health"), (200, {"ok": True}))


class Telegram(unittest.TestCase):
    def setUp(self):
        self.updates, self.sent, self.asked, self.slept = [], [], [], []
        self.fail = []                              # what the next calls of the API raise
        self.bot = telegram.Bot(self.telegram, self.api, {1}, sleep=self.slept.append)
        quiet = patch("sys.stderr", io.StringIO())
        quiet.start()
        self.addCleanup(quiet.stop)

    def telegram(self, method, data):
        if method == "getUpdates":
            return {"result": [u for u in self.updates if u["update_id"] >= data["offset"]]}
        self.sent.append((data["chat_id"], data["text"]))
        return {"ok": True}

    def api(self, path, data):
        if self.fail:
            raise self.fail.pop(0)
        self.asked.append((path, data))
        return {"reply": "так"}

    def write(self, text, who=1, kind="private"):
        n = len(self.updates) + 1
        self.updates.append({"update_id": n, "message": {"message_id": n + 100, "from": {"id": who},
                                                          "chat": {"id": who, "type": kind}, "text": text}})
        self.bot.step()
        return self.sent[-1][1] if self.sent else None

    def test_a_message_goes_to_the_api_and_back_once(self):
        self.assertEqual(self.write("Привіт"), "так")
        self.assertEqual(self.asked, [("chat", {"user": "tg:1", "text": "Привіт", "id": "101"})])
        self.bot.step()
        self.assertEqual(len(self.asked), 1)

    def test_strangers_groups_and_pictures(self):
        self.assertIn("2", self.write("Привіт", who=2))
        self.assertEqual(self.write(None), telegram.TEXT)
        self.write("Привіт", kind="group")
        self.assertEqual((self.asked, len(self.sent)), ([], 2))
        self.assertEqual(telegram.allowed("1, 2"), {1, 2})
        self.assertIsNone(telegram.allowed(" "))
        self.bot.allow = telegram.allowed("")
        self.assertEqual(self.write("Привіт", who=2), "так")

    def test_the_commands(self):
        self.assertEqual(self.write("/start"), telegram.START)
        self.assertEqual(self.write("/forget"), telegram.SURE)
        self.assertEqual(self.asked, [])
        self.write("/new"), self.write("/forget_yes")
        self.assertEqual(self.asked, [("end", {"user": "tg:1"}), ("forget", {"user": "tg:1"})])

    def test_a_restart_of_the_api_loses_nothing_and_a_bad_line_does_not_stop_the_bot(self):
        self.fail = [ConnectionRefusedError(), telegram.Refused(503, {})]
        self.assertEqual(self.write("Привіт"), "так")
        self.assertEqual(self.slept, [1, 2])
        self.fail = [telegram.Refused(500, {})]
        self.assertEqual(self.write("а"), telegram.BROKEN)
        self.fail = [telegram.Refused(413, {})]
        self.assertEqual(self.write("б"), telegram.LONG)
        self.assertEqual(self.write("в"), "так")


@unittest.skipIf(sys.version_info < (3, 14), "zstd is in the library since 3.14")
class Store(unittest.TestCase):
    def setUp(self):
        from compression import zstd
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / "data"
        self.files = {}
        for name, inside in (("world", "kb/w.sqlite"), ("index", "tok.json")):
            raw = io.BytesIO()
            with tarfile.open(fileobj=raw, mode="w") as tar:
                info = tarfile.TarInfo(inside)
                info.size, info.mtime = 5, 1_700_000_000
                tar.addfile(info, io.BytesIO(name.encode()))
            self.files[f"kb-{name}.tar.zst"] = zstd.compress(raw.getvalue())
        self.files["SHA256SUMS"] = "".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n"
                                           for n, b in self.files.items()).encode()
        self.asked = []
        for p in (patch.object(store, "opened", self.opened), patch.object(store, "ROOM", 0),
                  patch.object(store.time, "sleep", lambda s: None), patch("builtins.print")):
            p.start()
            self.addCleanup(p.stop)

    def opened(self, name, start=0):
        self.asked.append((name, start))
        rest = self.files[name][start:]
        r = io.BytesIO(rest[:40] if name != "SHA256SUMS" and start == 0 else rest)      # the first answer is cut
        r.status, r.headers = 206 if start else 200, {"Content-Length": str(len(rest))}
        return r

    def test_a_broken_download_goes_on_and_a_finished_store_is_left_alone(self):
        store.main(self.folder)
        self.assertEqual((self.folder / "kb/w.sqlite").read_text(), "world")
        self.assertEqual((self.folder / "tok.json").stat().st_mtime, 1_700_000_000)
        self.assertIn(("kb-world.tar.zst", 40), self.asked)
        self.assertFalse((self.folder / "download").exists())
        self.asked.clear()
        store.main(self.folder)
        self.assertEqual(self.asked, [])

    def test_a_wrong_file_is_not_unpacked_and_a_strange_store_is_not_overwritten(self):
        name = "kb-world.tar.zst"
        self.files[name] = self.files[name][:-1] + b"?"
        with self.assertRaises(SystemExit):
            store.main(self.folder)
        self.assertFalse((self.folder / "kb").exists())
        other = self.folder.with_name("other")
        (other / "kb").mkdir(parents=True)
        with self.assertRaises(SystemExit):
            store.main(other)


if __name__ == "__main__":
    unittest.main()
