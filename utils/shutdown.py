"""Leave nothing running when the process is told to stop.

A terminated process never runs its ``atexit`` hooks, so the managed
``llama-server`` stayed behind with its model in memory, and so did the batch
worker holding another one.

The work happens on a thread of its own, woken by the descriptor the
interpreter writes to from inside the signal handler. A Python-level handler
would not do: it waits for the main thread to run bytecode, and the main
thread sits inside Tk, or inside a model, for as long as it likes.
"""
from __future__ import annotations

import multiprocessing
import os
import signal
import sys
import threading
from multiprocessing.connection import wait

_SIGNALS = (signal.SIGTERM, signal.SIGHUP)
_PARENT_DIED = 1

#: Set before anything is stopped. What fails from then on fails because of
#: the shutdown, and must not be recorded as the fault of an image.
leaving = threading.Event()

#: The process that has a watcher. A forked worker inherits this module and
#: its parent's wakeup descriptor, but not the thread, so it needs its own.
_watched_pid: int | None = None


def install() -> None:
    """Stop owned processes on SIGTERM or SIGHUP. Call from the main thread.

    In a multiprocessing worker, the death of the parent counts as well: a
    worker waiting for its next job would otherwise wait for ever.
    """
    global _watched_pid
    if _watched_pid == os.getpid():
        return
    _watched_pid = os.getpid()
    reader, writer = os.pipe()
    os.set_blocking(writer, False)
    signal.set_wakeup_fd(writer, warn_on_full_buffer=False)
    for signum in _SIGNALS:
        # An ignored SIGHUP is nohup's doing, and stays ignored.
        if signal.getsignal(signum) is not signal.SIG_IGN:
            signal.signal(signum, _leave_to_the_watcher)
    threading.Thread(
        target=_watch, args=(reader,), name="shutdown-watcher", daemon=True
    ).start()


def _leave_to_the_watcher(_signum: int, _frame: object) -> None:
    """Replaces the default action, which ends the process on the spot."""


def _watch(reader: int) -> None:
    parent = multiprocessing.parent_process()
    sources = [reader] if parent is None else [reader, parent.sentinel]
    while True:
        ready = wait(sources)
        if reader in ready:
            asked = set(os.read(reader, 64)).intersection(_SIGNALS)
            if asked:
                _leave(128 + min(asked))
        elif ready:
            _leave(_PARENT_DIED)


def _leave(code: int) -> None:
    leaving.set()
    try:
        for child in multiprocessing.active_children():
            child.terminate()
        # Only if it was loaded: importing it here would be the first use.
        local_vlm = sys.modules.get("models.local_vlm")
        if local_vlm is not None:
            local_vlm.stop_server_now()
    finally:
        os._exit(code)
