"""Shared engine import and terminal-output capture for GUI workers."""
import re
import sys
import threading

from eis_fitter import engine

_ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')


def strip_ansi(text):
    """Remove ANSI escape codes."""
    return _ANSI_RE.sub('', text)


def get_engine():
    """Return the same engine used by the terminal interface."""
    return engine


class _ThreadRouter:
    """Stands in for sys.stdout and sends each thread's text to its own capture.

    Workers run in parallel with the interface, so swapping sys.stdout for one
    of them would also catch, or lose, the output of the others.
    """

    def __init__(self, original):
        self.original = original
        self.captures = {}

    def write(self, text):
        capture = self.captures.get(threading.get_ident())
        if capture is not None:
            capture.write(text)
        elif self.original is not None:
            self.original.write(text)
        return len(text)

    def flush(self):
        if self.original is not None:
            self.original.flush()


_lock = threading.Lock()


class PrintCapture:
    """Send lines printed by the current thread to a callback.

    Usage:
        with PrintCapture(signal.emit):
            some_function_that_prints()
    """

    def __init__(self, callback):
        self.callback = callback
        self._pending = ""

    def __enter__(self):
        with _lock:
            if not isinstance(sys.stdout, _ThreadRouter):
                sys.stdout = _ThreadRouter(sys.stdout)
            self._router = sys.stdout
            self._thread = threading.get_ident()
            self._previous = self._router.captures.get(self._thread)
            self._router.captures[self._thread] = self
        return self

    def __exit__(self, *args):
        with _lock:
            if self._previous is not None:
                self._router.captures[self._thread] = self._previous
            else:
                self._router.captures.pop(self._thread, None)
            if not self._router.captures and sys.stdout is self._router:
                sys.stdout = self._router.original
        self._emit(self._pending)
        self._pending = ""

    def _emit(self, line):
        line = strip_ansi(line)
        if line.strip():
            self.callback(line)

    def write(self, text):
        *lines, self._pending = (self._pending + text).split("\n")
        for line in lines:
            self._emit(line)
