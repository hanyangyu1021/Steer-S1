"""Finish Python cleanup without entering Isaac's interpreter teardown."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import traceback


EXIT_FILE_ENV = "ROBODOJO_CLIENT_EXIT_FILE"


def request_exit(code: int, reason: str) -> None:
    """Tell the parent before unwinding potentially blocking native cleanup."""
    filename = os.environ.get(EXIT_FILE_ENV)
    if not filename:
        return
    path = Path(filename)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        temp.write_text(json.dumps({"pid": os.getpid(), "code": code, "reason": reason}) + "\n")
        temp.replace(path)
    except OSError:
        # Preserve the original exception if the shared filesystem is unavailable.
        traceback.print_exc()


def run_and_exit(callback) -> None:
    """Run native finally blocks, then bypass C++/atexit destruction at exit.

    The native entrypoint must finalize its recordings in finally. os._exit is
    deliberately AFTER that callback, never in the policy RPC error handler.
    """
    code = 0
    try:
        callback()
    except SystemExit as exc:
        code = 0 if exc.code is None else exc.code
        if not isinstance(code, int):
            print(code, file=sys.stderr)
            code = 1
    except KeyboardInterrupt:
        code = 130
    except BaseException:
        traceback.print_exc()
        code = 1
    request_exit(code, "native_entrypoint_finished")
    # Ordinary Python exit can hang in Isaac/Omniverse destructors or repeatedly
    # invoke a crash reporter after a policy exception has already been handled.
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(code)


class ClientShutdownMonitor:
    """A PID-scoped deadline, independent of the overall evaluation timeout."""

    def __init__(self, path: Path):
        self.path = path
        self.request = None
        self.started_at = None

    def expired(self, pid: int, now: float, grace_s: float) -> bool:
        if self.request is None:
            try:
                request = json.loads(self.path.read_text())
            except (OSError, ValueError):
                return False
            if (not isinstance(request, dict) or request.get("pid") != pid
                    or type(request.get("code")) is not int):
                return False
            self.request = request
            self.started_at = now
        return now - self.started_at >= grace_s
