"""Python 3.10 ROS/tlop bridge for TianJi OpenPI inference.

Run this with the ROS Humble Python environment. The OpenPI inference process
talks to this bridge over localhost JSON lines, so OpenPI can stay on Python
3.11 while tlop_arm_driver stays on Python 3.10.
"""

from __future__ import annotations

import argparse
import json
import os
import socketserver
import sys
import threading
from pathlib import Path
from typing import Any


def _jsonable(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


class TianJiBridge:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.teleop_root = Path(args.teleop_root).resolve()
        self.controller = None
        self.lock = threading.Lock()

    def start(self) -> None:
        os.chdir(self.teleop_root)
        for rel_path in (
            "tlop_ws/src/tlop_arm_driver-main",
            "tlop_ws/install/tlop_arm_driver/lib/python3.10/site-packages",
            "tlop_ws/install/spr_arm_interfaces/local/lib/python3.10/dist-packages",
        ):
            sys.path.insert(0, str(self.teleop_root / rel_path))

        import tlop_arm_driver as tlop  # noqa: PLC0415

        self.controller = tlop.start(
            transport=self.args.transport,
            left_ns=self.args.left_ns,
            right_ns=self.args.right_ns,
            service_timeout=self.args.service_timeout,
            pose_timeout=self.args.pose_timeout,
            gripper_timeout=self.args.gripper_timeout,
            trace_enabled=False,
            udp_feedback_hz=self.args.udp_feedback_hz,
            udp_step_ack=self.args.udp_step_ack,
        )
        if not self.controller.wait_ready(self.args.ready_timeout):
            raise RuntimeError(f"tlop controller not ready: {self.controller.last_error}")
        print("[Bridge] tlop controller ready", flush=True)

    def close(self) -> None:
        if self.controller is not None and hasattr(self.controller, "stop"):
            self.controller.stop()

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        cmd = request.get("cmd")
        with self.lock:
            if cmd == "ping":
                return {"ok": True, "result": "pong"}
            if cmd == "get_state":
                left_q, right_q = self.controller.get_psn()
                return {
                    "ok": True,
                    "result": {
                        "left_q": _jsonable(left_q),
                        "right_q": _jsonable(right_q),
                        "left_matrix": _jsonable(self.controller.get_matrix("L")),
                        "right_matrix": _jsonable(self.controller.get_matrix("R")),
                    },
                }
            if cmd == "step":
                ok = self.controller.step(request["left_cmd"], request["right_cmd"])
                return {"ok": bool(ok), "error": "" if ok else str(self.controller.last_error)}
            if cmd == "set_gripper":
                ok = self.controller.set_gripper(str(request["side"]), open=bool(request["open"]))
                return {"ok": bool(ok), "error": "" if ok else str(self.controller.last_error)}
            if cmd == "close":
                self.close()
                return {"ok": True}
        return {"ok": False, "error": f"unknown command: {cmd!r}"}


class RequestHandler(socketserver.StreamRequestHandler):
    bridge: TianJiBridge

    def handle(self) -> None:
        for raw_line in self.rfile:
            try:
                request = json.loads(raw_line.decode("utf-8"))
                response = self.bridge.handle(request)
            except Exception as exc:
                response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            self.wfile.write((json.dumps(response) + "\n").encode("utf-8"))
            self.wfile.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=17088)
    parser.add_argument("--teleop-root", default="/home/server/aproject_pi/teleop_test_100")
    parser.add_argument("--transport", default="udp")
    parser.add_argument("--left-ns", default="/spr_arm_driver_l")
    parser.add_argument("--right-ns", default="/spr_arm_driver_r")
    parser.add_argument("--service-timeout", type=float, default=0.2)
    parser.add_argument("--pose-timeout", type=float, default=1.0)
    parser.add_argument("--gripper-timeout", type=float, default=10.0)
    parser.add_argument("--ready-timeout", type=float, default=3.0)
    parser.add_argument("--udp-feedback-hz", type=float, default=50.0)
    parser.add_argument("--udp-step-ack", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bridge = TianJiBridge(args)
    bridge.start()
    RequestHandler.bridge = bridge
    server = socketserver.ThreadingTCPServer((args.host, args.port), RequestHandler)
    server.daemon_threads = True
    print(f"[Bridge] listening on {args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("[Bridge] stopped by user", flush=True)
    finally:
        server.shutdown()
        server.server_close()
        bridge.close()


if __name__ == "__main__":
    main()
