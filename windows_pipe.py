"""Start Chromium with inherited DevTools pipe handles on Windows."""

import msvcrt
import os
import subprocess
from threading import Event
from time import monotonic


class WindowsPipe:
    def __init__(self, reader, writer):
        self.reader = reader
        self.writer = writer
        self.stopped = Event()
        self.timeout = None
        os.set_blocking(reader, False)
        os.set_blocking(writer, False)

    def settimeout(self, timeout):
        self.timeout = timeout

    def recv(self, size):
        deadline = None if self.timeout is None else monotonic() + self.timeout
        while not self.stopped.is_set():
            try:
                return os.read(self.reader, size)
            except BrokenPipeError:
                return b""
            except BlockingIOError:
                if deadline is not None and monotonic() >= deadline:
                    raise TimeoutError("Chrome did not reply in time.") from None
                self.stopped.wait(0.005)
        return b""

    def sendall(self, data):
        remaining = memoryview(data)
        deadline = monotonic() + (self.timeout if self.timeout is not None else 0.25)
        while remaining and not self.stopped.is_set():
            try:
                sent = os.write(self.writer, remaining)
            except BlockingIOError:
                sent = 0
            remaining = remaining[sent:]
            if not sent:
                if monotonic() >= deadline:
                    raise TimeoutError("Chrome stopped reading keyboard events.")
                self.stopped.wait(0.005)
        if remaining:
            raise BrokenPipeError("The Chrome pipe is closed.")

    def shutdown(self, _how):
        self.stopped.set()

    def close(self):
        self.stopped.set()
        os.close(self.writer)
        os.close(self.reader)


def start_browser(command):
    reader, child_writer = os.pipe()
    try:
        child_reader, writer = os.pipe()
    except OSError:
        os.close(reader)
        os.close(child_writer)
        raise

    try:
        channel = WindowsPipe(reader, writer)
        handles = [msvcrt.get_osfhandle(child_reader), msvcrt.get_osfhandle(child_writer)]
        for handle in handles:
            os.set_handle_inheritable(handle, True)
        # Chrome interprets the two decimal values as inherited Win32 handles.
        switch = "--remote-debugging-io-pipes=" + ",".join(map(str, handles))
        startup = subprocess.STARTUPINFO(lpAttributeList={"handle_list": handles})
        process = subprocess.Popen(
            [*command, switch],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            startupinfo=startup,
            close_fds=True,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    except BaseException:
        os.close(reader)
        os.close(writer)
        raise
    finally:
        os.close(child_reader)
        os.close(child_writer)
    return channel, process
