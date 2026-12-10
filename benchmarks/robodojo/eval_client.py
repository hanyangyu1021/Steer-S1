"""Run the official Isaac client with enough RPC time for GPT rate-limit waits."""
from pathlib import Path
import os
import runpy
import sys

from client_server.ws.model_client import WsModelClient
from client_server.ws.protocol.exceptions import WsError
from benchmarks.robodojo.client_shutdown import request_exit, run_and_exit

_original_init = WsModelClient.__init__
_original_run = WsModelClient._run


def _init_with_planner_timeout(self, *args, **kwargs):
    kwargs.setdefault("request_timeout_s", 86400.0)
    _original_init(self, *args, **kwargs)


def _run_with_fatal_policy_errors(self, coro):
    """A failed policy RPC is an infrastructure error, not another eval seed."""
    try:
        return _original_run(self, coro)
    except (WsError, TimeoutError, ConnectionError) as exc:
        # Native main catches Exception and starts another seed without adding
        # a success/failure. SystemExit reaches its video-finalization finally.
        request_exit(2, "fatal_policy_rpc")
        print(f"[FATAL policy RPC] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc


def main():
    # Resolve the lazy client import before Isaac prepends its pip archive.
    # Otherwise websockets 16 can load a bundled older websockets.client and
    # fail importing backoff when the first policy connection is created.
    import websockets
    from websockets.asyncio.client import connect

    websockets.connect = connect
    if os.environ.get("ROBODOJO_GPT_VISUAL", "1") == "1":
        WsModelClient.__init__ = _init_with_planner_timeout
    WsModelClient._run = _run_with_fatal_policy_errors
    root = Path(os.environ["ROBODOJO_PATH"])
    from benchmarks.robodojo.paper_case import install_native_case
    install_native_case(root)
    runpy.run_path(str(root / "src/eval_client/main.py"), run_name="__main__")


if __name__ == "__main__":
    run_and_exit(main)
