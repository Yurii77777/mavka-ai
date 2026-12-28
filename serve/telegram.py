"""Мавка in Telegram: private messages go to the API, its replies go back.

The bot asks Telegram for messages itself (long polling): it needs no domain, no certificate and no open port.
It keeps nothing. A message is marked as read only after its answer, and its number goes to the API:
after a restart the same message is not heard twice.

usage: TELEGRAM_BOT_TOKEN=... MAVKA_API_KEY=... python3 -I serve/telegram.py       see docs/deploy.md
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

START = ("Привіт! Я Мавка. Я ще мала: рахую до трьох і вчуся з розмови.\n\n"
         "Усе, що ти пишеш, я зберігаю, щоб пам’ятати нашу розмову. Коли кілька людей кажуть те саме про світ, "
         "я можу розповісти це іншим, але без імен.\n\n"
         "/new — почати нову розмову\n/forget — стерти все, що я знаю від тебе")
NEW = "Добре, почнімо спочатку."
SURE = "Я зітру всі наші розмови й усе, що знаю від тебе. Повернути не вийде. Якщо справді хочеш, надішли /forget_yes"
FORGOT = "Готово. Я все забула."
TEXT = "Я розумію лише текст."
LONG = "Це для мене задовго. Скажи коротше, будь ласка."
BROKEN = "Ой, у мене щось зламалося. Спробуй сказати інакше."
STRANGER = "Я поки розмовляю лише зі знайомими. Твій номер у Telegram: {}"


class Refused(Exception):
    """The other side answered with an error: its status and its body."""
    def __init__(self, status, data):
        super().__init__(status)
        self.status, self.data = status, data


def post(url, data, headers=(), timeout=180):
    request = urllib.request.Request(url, json.dumps(data).encode(),
                                     {"Content-Type": "application/json", **dict(headers)})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        with e:
            try:
                data = json.load(e)
            except ValueError:
                data = {}
        raise Refused(e.code, data if type(data) is dict else {}) from None


def allowed(text):
    """"1,2" -> these people only; nothing -> everyone (None)."""
    return {int(x) for x in text.replace(",", " ").split()} or None


class Bot:
    def __init__(self, telegram, api, allow, *, sleep=time.sleep):
        self.telegram, self.api, self.allow, self.sleep = telegram, api, allow, sleep
        self.offset = 0

    def patient(self, call, *args):
        """Until the other side is there again: a restart of a neighbour loses no message."""
        wait = 1
        while True:
            try:
                return call(*args)
            except Refused as e:
                if e.status < 500 and e.status != 429:
                    raise
                pause = (e.data.get("parameters") or {}).get("retry_after") or wait
                if e.status == 500 and call == self.api:      # she could not answer this line: another try changes nothing
                    raise
                why = e.status
            except (OSError, ValueError) as e:
                pause, why = wait, type(e).__name__
            print(f"wait {pause}s: {why}", file=sys.stderr, flush=True)
            self.sleep(pause)
            wait = min(wait * 2, 60)

    def say(self, chat, text):
        try:
            self.patient(self.telegram, "sendMessage", {"chat_id": chat, "text": text[:4096]})
        except Refused as e:                        # the person blocked the bot, or the chat is gone
            print(f"not delivered: {e.status}", file=sys.stderr, flush=True)

    def answer(self, message):
        who, text = message["from"]["id"], message.get("text")
        if self.allow is not None and who not in self.allow:
            return STRANGER.format(who)
        if not text or not text.strip():
            return TEXT
        user, word = f"tg:{who}", text.split()[0].split("@")[0].lower()
        try:
            if word == "/start":
                return START
            if word == "/new":
                self.patient(self.api, "end", {"user": user})
                return NEW
            if word == "/forget":
                return SURE
            if word == "/forget_yes":
                self.patient(self.api, "forget", {"user": user})
                return FORGOT
            return self.patient(self.api, "chat", {"user": user, "text": text,
                                                   "id": str(message["message_id"])})["reply"]
        except Refused as e:
            print(f"refused: {e.status}", file=sys.stderr, flush=True)
            if e.status == 401:
                sys.exit("the API does not know this MAVKA_API_KEY")
            return LONG if e.status == 413 else BROKEN

    def step(self):
        updates = self.patient(self.telegram, "getUpdates", {"offset": self.offset, "timeout": 50,
                                                             "allowed_updates": ["message"]})["result"]
        for update in updates:
            message = update.get("message") or {}
            if message.get("chat", {}).get("type") == "private" and "from" in message:
                self.say(message["chat"]["id"], self.answer(message))
            self.offset = update["update_id"] + 1


def main():
    env = os.environ
    token, key = env.get("TELEGRAM_BOT_TOKEN", "").strip(), env.get("MAVKA_API_KEY", "")
    if not token:
        print("no TELEGRAM_BOT_TOKEN: the bot is off", file=sys.stderr)
        return
    try:
        allow = allowed(env.get("MAVKA_TG_ALLOW", ""))
    except ValueError:
        sys.exit("MAVKA_TG_ALLOW must be numbers of people with commas between them, or empty for everyone")
    base, host = env.get("MAVKA_API_URL", "http://127.0.0.1:8080"), env.get("TELEGRAM_API_URL", "https://api.telegram.org")
    bot = Bot(lambda method, data: post(f"{host}/bot{token}/{method}", data, timeout=70),
              lambda path, data: post(f"{base}/v1/{path}", data, {"Authorization": "Bearer " + key}), allow)
    print("listening", file=sys.stderr, flush=True)
    while True:
        try:
            bot.step()
        except Refused as e:
            if e.status in (401, 404):
                sys.exit("Telegram does not know this TELEGRAM_BOT_TOKEN")
            print(f"Telegram: {e.status}", file=sys.stderr, flush=True)     # 409: another copy of the bot is running
            time.sleep(10)


if __name__ == "__main__":
    main()
