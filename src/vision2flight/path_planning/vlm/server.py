"""One resident Qwen instance, shared by local simulator processes."""
import json
import os
from pathlib import Path
import socket
from socketserver import StreamRequestHandler, TCPServer
from time import perf_counter

import numpy as np

from .model import DEFAULT, Qwen
from .front import FrontFrame
from .tool import Frame


def model_options(parser):
    env = {}
    path = Path(".env")
    if path.is_file():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip().startswith("V2F_"):
                env[key.strip()] = value.strip().strip("'\"")
    env.update(os.environ)
    parser.add_argument("--backend", choices=["local", "server"], default=env.get("V2F_BACKEND", "local"))
    parser.add_argument("--port", type=int, default=env.get("V2F_PORT", "18421"))
    parser.add_argument("--model-dir", type=Path, default=env.get("V2F_MODEL_DIR", DEFAULT))
    parser.add_argument("--device", choices=["cpu", "cuda"], default=env.get("V2F_DEVICE", "cuda"))


class Client:
    def __init__(self, port):
        self.port = port
        print("Connected to", self.request("camera_status"), flush=True)

    def request(self, method, frame=None, **params):
        payload = b""
        if frame is not None:
            params["origin"] = frame.origin.tolist()
            if isinstance(frame, Frame):
                params.update(eye=frame.eye.tolist(), rotation=frame.rotation.tolist(), focal=frame.focal)
            payload = frame.rgb.tobytes() + frame.depth.astype("<f4", copy=False).tobytes()
        try:
            with socket.create_connection(("127.0.0.1", self.port), timeout=120) as conn:
                conn.sendall(json.dumps([method, params]).encode() + b"\n" + payload)
                with conn.makefile("rb") as stream:
                    response = json.loads(stream.readline(65536))
        except OSError as exc:
            raise SystemExit(f"Qwen server on port {self.port}: {exc}. Start vision2flight-vlm serve") from exc
        if "error" in response:
            raise RuntimeError(response["error"])
        return response["result"]

    def ring_order(self, frame, task, count_limit=3):
        return tuple(self.request("order", frame, task=task, count_limit=count_limit))

    def plan_rings(self, frame, color):
        start = perf_counter()
        points = self.request("rings", frame, color=color)
        return points, 1000*(perf_counter()-start)

    def plan(self, frame, goal, task, count=2):
        start = perf_counter()
        path, code = self.request("plan", frame, goal=list(goal), task=task, count=count)
        return np.asarray(path), code, 1000*(perf_counter()-start)


class Handler(StreamRequestHandler):
    timeout = 10

    def handle(self):
        try:
            method, params = json.loads(self.rfile.readline(65536))
            response = {"result": self.run(method, params)}
        except Exception as exc:
            response = {"error": str(exc)}
        self.wfile.write(json.dumps(response).encode() + b"\n")

    def run(self, method, p):
        model = self.server.model
        if method == "camera_status":
            return f"Qwen3-VL {model.device} (PID {os.getpid()})"
        if method not in ("plan", "rings", "order"):
            raise ValueError("Unknown request")
        h, w = 240, 320
        rgb = np.frombuffer(self.rfile.read(h*w*3), np.uint8).reshape(h, w, 3)
        depth = np.frombuffer(self.rfile.read(h*w*4), "<f4").reshape(h, w)
        origin = np.asarray(p["origin"])
        camera = Frame if method == "plan" else FrontFrame
        frame = camera(rgb, depth, np.asarray(p["eye"]), np.asarray(p["rotation"]), origin, p["focal"])
        if method == "plan":
            path, code, _ = model.plan(frame, np.asarray(p["goal"]), p["task"], p["count"])
            return path.tolist(), code
        if method == "order":
            return model.ring_order(frame, p["task"], p["count_limit"])
        return model.plan_rings(frame, p["color"])[0]


def serve(args):
    with TCPServer(("127.0.0.1", args.port), Handler) as server:
        server.model = Qwen(args.model_dir, args.device)
        print(f"Qwen ready on 127.0.0.1:{args.port} ({args.device}, PID {os.getpid()})", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
