"""A terminated Skiagrafia must not leave its model server or workers behind.

Real processes, because the fault is in what the operating system does to
them; ``sleep`` stands in for the model server. The owner's main thread is
parked in Tcl's event loop, as the application's is, and another thread holds
the server's lock, as an inference in progress does.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

_OWN_A_SERVER = """
import subprocess, threading
import models.local_vlm as vlm
def own_a_server():
    vlm._SERVER.process = subprocess.Popen(["sleep", "60"], stdout=subprocess.DEVNULL)
    threading.Thread(target=lambda: (vlm._SERVER.lock.acquire(), threading.Event().wait()), daemon=True).start()
    return vlm._SERVER.process.pid
"""

_APPLICATION = _OWN_A_SERVER + """
import tkinter
from utils import shutdown
shutdown.install()
print(own_a_server(), flush=True)
tkinter.Tcl().eval("vwait forever")
"""

_BATCH = _OWN_A_SERVER + """
import os, time
from core.batch_runner import _new_pool
from utils import shutdown
def worker():
    return own_a_server(), os.getpid()
if __name__ == "__main__":
    shutdown.install()
    pool = _new_pool(1)
    print(*pool.submit(worker).result(), flush=True)
    time.sleep(60)
"""


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _left_behind(tmp_path: Path, source: str, signum: int) -> list[int]:
    """Signal a process that owns others; return those still running after it."""
    script = tmp_path / "owner.py"
    script.write_text(source)
    with subprocess.Popen(  # noqa: S603 — this interpreter, on a script written above
        [sys.executable, str(script)],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
    ) as owner:
        assert owner.stdout is not None
        owned = [int(pid) for pid in owner.stdout.readline().split()]
        try:
            assert owned, "the owner did not start"
            owner.send_signal(signum)
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline and any(map(_is_running, owned)):
                time.sleep(0.05)
            return [pid for pid in owned if _is_running(pid)]
        finally:
            owner.kill()
            for pid in owned:
                if _is_running(pid):
                    os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP])
def test_a_terminated_application_takes_its_model_server_along(tmp_path: Path, signum: int) -> None:
    assert _left_behind(tmp_path, _APPLICATION, signum) == []


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGKILL])
def test_a_batch_takes_its_worker_and_the_workers_server_along(tmp_path: Path, signum: int) -> None:
    assert _left_behind(tmp_path, _BATCH, signum) == []
