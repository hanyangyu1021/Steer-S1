"""XPolicyLab-protocol proxy: Isaac client <-> GPT planner <-> steerable WAM."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

import yaml


def _add_xpolicylab(robodojo_path: Path) -> Path:
    xpl = robodojo_path / "XPolicyLab"
    if not (xpl / "client_server" / "ws" / "model_server.py").is_file():
        raise FileNotFoundError(
            f"XPolicyLab WebSocket server not found under {xpl}. "
            "Set ROBODOJO_PATH to the RoboDojo checkout that vendors XPolicyLab."
        )
    root = str(xpl)
    if root not in sys.path:
        sys.path.insert(0, root)
    return xpl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve RoboDojo GPT-WAM through the XPolicyLab WebSocket protocol."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("deploy_policy.yml"),
    )
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--wam-host")
    parser.add_argument("--wam-port", type=int)
    parser.add_argument("--robodojo-path", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"config must be a YAML mapping: {args.config}")
    if args.host is not None:
        cfg["host"] = args.host
    if args.port is not None:
        cfg["port"] = args.port
    if args.wam_host is not None:
        cfg["wam_host"] = args.wam_host
    if args.wam_port is not None:
        cfg["wam_port"] = args.wam_port

    robodojo = args.robodojo_path or os.environ.get("ROBODOJO_PATH")
    if not robodojo:
        raise ValueError("Set --robodojo-path or ROBODOJO_PATH to your RoboDojo checkout.")
    _add_xpolicylab(Path(robodojo))

    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    from .online import create_policy

    policy = create_policy(cfg)
    port = cfg.get("port")
    server = PolicyServer(
        policy,
        PolicyServerConfig(
            host=str(cfg.get("host") or "0.0.0.0"),
            port=int(port) if port is not None else 19000,
            ws_ping_interval_s=float(cfg.get("ws_ping_interval_s", 20.0)),
            ws_ping_timeout_s=float(cfg.get("ws_ping_timeout_s", 120.0)),
        ),
    )
    try:
        asyncio.run(server.serve_forever())
    except KeyboardInterrupt:
        policy.close()


if __name__ == "__main__":
    main()
