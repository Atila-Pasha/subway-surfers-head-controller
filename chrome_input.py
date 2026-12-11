"""Send game keys through a private pipe to the controller's Chrome process."""

from collections import deque
from contextlib import AbstractContextManager
import json
import os
import socket
import subprocess
import sys
from threading import Condition, Thread
from time import monotonic
from urllib.parse import urlsplit

KEYS = {"Left": ("ArrowLeft", 37), "Up": ("ArrowUp", 38),
        "Right": ("ArrowRight", 39), "Down": ("ArrowDown", 40)}
KEY_HOLD = 0.034
MAX_KEY_AGE = 0.075
MEMORY_TRIM_INTERVAL = 600
MEMORY_CHECK_INTERVAL = 5


def start_linux_browser(command):
    import fcntl

    client, child = socket.socketpair()
    try:
        # Chrome reads commands from fd 3 and writes responses to fd 4.
        fd = fcntl.fcntl(child.fileno(), fcntl.F_DUPFD_CLOEXEC, 10)
        try:
            actions = [
                (os.POSIX_SPAWN_DUP2, fd, 3),
                (os.POSIX_SPAWN_DUP2, fd, 4),
                (os.POSIX_SPAWN_CLOSE, fd),
                (os.POSIX_SPAWN_OPEN, 0, os.devnull, os.O_RDONLY, 0),
                (os.POSIX_SPAWN_OPEN, 1, os.devnull, os.O_WRONLY, 0),
                (os.POSIX_SPAWN_OPEN, 2, os.devnull, os.O_WRONLY, 0),
            ]
            pid = os.posix_spawnp(command[0], command, os.environ, file_actions=actions, setsid=True)
        finally:
            os.close(fd)
    except BaseException:
        client.close()
        raise
    finally:
        child.close()
    return client, pid


class ChromeInput(AbstractContextManager):
    def __init__(self, command, game_url, windows):
        self.windows = windows
        self.game_url = urlsplit(game_url)
        self.game_page_active = True
        self.condition = Condition()
        self.pending = deque(maxlen=8)
        self.held = {}
        self.closing = False
        self.failure = None
        self.next_id = 0
        self.buffer = bytearray()
        self.next_memory_trim = monotonic() + MEMORY_TRIM_INTERVAL
        self.memory_trim_id = None
        self.memory_trim_pending = False
        self.memory_idle_since = None
        command = [*command, "--remote-debugging-pipe"]
        self.process = None
        if sys.platform == "win32":
            from windows_pipe import start_browser

            self.channel, self.process = start_browser(command)
            self.pid = self.process.pid
        else:
            self.channel, self.pid = start_linux_browser(command)
        self.reader = Thread(target=self._read, name="chrome-replies", daemon=True)
        self.writer = Thread(target=self._dispatch, name="chrome-input", daemon=True)
        try:
            self.channel.settimeout(8.0)
            self.target, self.session = self._attach()
            self._call("Target.setDiscoverTargets", {"discover": True})
            self.channel.settimeout(None)
            self.reader.start()
            self.writer.start()
        except (OSError, RuntimeError) as exc:
            self.close()
            raise RuntimeError(
                f"Could not connect to the game window. If it is already open, close it and restart. {exc}"
            ) from exc
        except BaseException:
            self.close()
            raise

    def _send(self, method, params=None, session=None):
        self.next_id += 1
        message = {"id": self.next_id, "method": method}
        if params:
            message["params"] = params
        if session:
            message["sessionId"] = session
        self.channel.sendall(json.dumps(message, separators=(",", ":")).encode() + b"\0")
        return self.next_id

    def _receive(self):
        while (end := self.buffer.find(0)) < 0:
            chunk = self.channel.recv(65536)
            if not chunk:
                raise RuntimeError("The Chrome connection closed.")
            self.buffer.extend(chunk)
        data = bytes(self.buffer[:end])
        del self.buffer[:end + 1]
        return json.loads(data)

    def _call(self, method, params=None):
        ident = self._send(method, params)
        while True:
            result = self._receive()
            if result.get("id") != ident:
                continue
            if error := result.get("error"):
                raise RuntimeError(f"{method}: {error['message']}")
            return result.get("result", {})

    def _matches_game(self, url):
        page = urlsplit(url)
        return (page.netloc, page.path.rstrip("/")) == (self.game_url.netloc, self.game_url.path.rstrip("/"))

    def _attach(self):
        deadline = monotonic() + 24
        while monotonic() < deadline:
            targets = self._call("Target.getTargets").get("targetInfos", ())
            for target in targets:
                if target["type"] == "page" and self._matches_game(target["url"]):
                    ident = target["targetId"]
                    session = self._call("Target.attachToTarget", {"targetId": ident, "flatten": True})
                    return ident, session["sessionId"]
            with self.condition:
                self.condition.wait(0.10)
        raise RuntimeError("The Subway Surfers page did not load in Chrome.")

    def _fail(self, message):
        with self.condition:
            if not self.closing:
                self.failure = message
                self.condition.notify_all()

    def _read(self):
        try:
            while True:
                message = self._receive()
                method = message.get("method")
                params = message.get("params", {})
                if method == "Target.targetInfoChanged":
                    info = params.get("targetInfo", {})
                    if info.get("targetId") == self.target:
                        with self.condition:
                            self.game_page_active = self._matches_game(info["url"])
                if method == "Target.detachedFromTarget":
                    if params.get("sessionId") == self.session:
                        self._fail("The game tab was closed.")
                        return
                if self.memory_trim_id is not None and message.get("id") == self.memory_trim_id:
                    if message.get("error"):
                        with self.condition:
                            # Some Chromium builds do not expose the maintenance command.
                            self.next_memory_trim = float("inf")
                    continue
                if message.get("id") and message.get("error"):
                    self._fail(f"Chrome rejected a key event: {message['error']['message']}")
                    return
        except (OSError, ValueError, RuntimeError):
            self._fail("The Chrome game window disconnected.")

    def tap(self, command, captured=None):
        if not self.windows.focused():
            return False
        now = monotonic()
        with self.condition:
            if self.failure or self.closing or not self.game_page_active:
                return False
            self.memory_idle_since = None
            self.memory_trim_pending = False
            self.pending.append((command, now if captured is None else captured))
            self.condition.notify()
        return True

    def maintain_memory(self, now):
        if now < self.next_memory_trim:
            return
        focused = self.windows.focused()
        with self.condition:
            if self.closing or self.failure or now < self.next_memory_trim:
                return
            if focused or not self.game_page_active:
                self.memory_idle_since = None
                self.memory_trim_pending = False
            elif self.memory_idle_since is None:
                self.memory_idle_since = now
            elif now - self.memory_idle_since >= MEMORY_CHECK_INTERVAL:
                self.memory_trim_pending = True
                self.condition.notify()

    def _key(self, command, event_type):
        key, code = KEYS[command]
        self._send(
            "Input.dispatchKeyEvent",
            {"type": event_type, "key": key, "code": key, "windowsVirtualKeyCode": code},
            self.session,
        )

    def _dispatch(self):
        try:
            while True:
                trim_memory = False
                with self.condition:
                    # A queued press never waits for a different key's release.
                    if self.failure:
                        return
                    now = monotonic()
                    due = [key for key, until in self.held.items() if until <= now or self.closing]
                    for key in due:
                        del self.held[key]
                    if self.closing:
                        pending = None
                    elif self.pending:
                        pending = self.pending.popleft()
                    elif self.memory_trim_pending and not self.held and not due:
                        self.memory_trim_pending = False
                        self.memory_idle_since = None
                        self.next_memory_trim = now + MEMORY_TRIM_INTERVAL
                        self.memory_trim_id = self.next_id + 1
                        trim_memory = True
                        pending = None
                    elif not due:
                        timeout = min(self.held.values()) - now if self.held else None
                        self.condition.wait(timeout)
                        continue
                    else:
                        pending = None

                for key in due:
                    self._key(key, "keyUp")
                if trim_memory:
                    self._send("Memory.simulatePressureNotification", {"level": "moderate"})
                if self.closing and pending is None:
                    return
                if pending is None:
                    continue

                key, captured = pending
                if not self.game_page_active or monotonic() - captured > MAX_KEY_AGE:
                    continue
                if key in self.held:
                    self._key(key, "keyUp")
                self._key(key, "rawKeyDown")
                self.held[key] = monotonic() + KEY_HOLD
        except (OSError, RuntimeError):
            self._fail("Could not send input to the Chrome game window.")

    def close(self):
        with self.condition:
            self.closing = True
            self.condition.notify_all()
        if self.writer.is_alive():
            self.writer.join(timeout=0.25)
        try:
            self.channel.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        if self.reader.is_alive():
            self.reader.join(timeout=0.25)
        if self.writer.is_alive():
            self.writer.join(timeout=0.25)
        self.channel.close()
        if self.process is not None:
            try:
                self.process.wait(timeout=0.8)
            except subprocess.TimeoutExpired:
                pass
            return
        deadline = monotonic() + 0.8
        while True:
            try:
                finished, _ = os.waitpid(self.pid, os.WNOHANG)
            except ChildProcessError:
                break
            if finished or monotonic() >= deadline:
                break
            with self.condition:
                self.condition.wait(0.04)

    def __exit__(self, *exc):
        self.close()
