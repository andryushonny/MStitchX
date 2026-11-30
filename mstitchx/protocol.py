"""MControl <-> MStitchX: JSON lines both ways (one object per line, UTF-8), over the stitcher's stdin/stdout.
MControl owns the hardware; MStitchX asks, MControl decides and does. Pixels never go through the pipe: MControl
writes each frame to the recording folder (name.npy + name.json, as for MStitch) and sends its path.

MControl -> MStitchX
  {"type": "hello", "version": "0.10.0"}
  {"type": "start", "rec": DIR, "out": MAPDIR, "session": {camera: {w, h, um_per_px, matrix}, stage: {...}},
   "matcher": "pc"|"xfeat"|"xfeat*", "selection": ID, "rect": [x0, y0, x1, y1]}
  {"type": "frame", "path": DIR/r000_c001.npy, "meta": {...}}       meta as recorded (xyz_um, row, dir, col, ...)
  {"type": "telemetry", "seg": {...}}
  {"type": "pause"} | {"type": "resume"} | {"type": "finish"} | {"type": "stop"}
  {"type": "set", ...settings}                                        matcher, solve_every, preview_every
  {"type": "response", "re": N, "ok": true, "result": {...}} | {"type": "response", "re": N, "ok": false, "error": "..."}

MStitchX -> MControl
  {"type": "hello", "version": ..., "matchers": [...], "gpu": "..."}
  {"type": "status", "frames": n, "pairs_ok": n, "behind": n, "islands": n, "backlash_um": [..], "lag_s": s}
  {"type": "preview", "map": MAPDIR/preview}                         an MStitch-style map, redrawn where it changed
  {"type": "flag", "frame": id, "region": [x0, y0, x1, y1], "reason": "..."}
  {"type": "request", "id": N, "op": OP, "args": {...}}               MControl answers with a response
      ops: reshoot {region, why}      a region to scan again (MControl queues it; Play starts it)
           repeat_row {row}           this row again
           exposure {ms} | light {level} | slow_down {factor} | pause {} | resume {}
           goto {x, y} | snap {x, y}   one frame at a place (a bridge for a gap)
  {"type": "result", "map": MAPDIR, "report": {...}}
  {"type": "log", "msg": "..."}  |  {"type": "error", "error": "..."}
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from . import __version__
from .record import Frame


def bayer_grey(px: np.ndarray, fmt: str) -> np.ndarray:
    """A Bayer mosaic to grey at full resolution: the 3x3 binomial filter averages each 2x2 colour quad's
    neighbourhood (luminance without the mosaic's checkerboard)."""
    g = np.asarray(px, np.float32)
    if not fmt.startswith("bayer"):
        return g
    k = np.array([1.0, 2.0, 1.0], np.float32) / 4
    p = np.pad(g, 1, mode="reflect")
    g = k[0] * p[:-2] + k[1] * p[1:-1] + k[2] * p[2:]
    g = k[0] * g[:, :-2] + k[1] * g[:, 1:-1] + k[2] * g[:, 2:]
    return g


class Server:
    def __init__(self, out_stream):
        self.out = out_stream
        self.lock = threading.Lock()
        self.st = None
        self.args = {}
        self.next_id = 1
        self.paused = False
        self.flagged = set()
        self.t_last_preview = 0.0
        self.n = 0

    def send(self, obj):
        with self.lock:
            self.out.write(json.dumps(obj, default=float) + "\n")
            self.out.flush()

    def request(self, op, **args):
        rid = self.next_id
        self.next_id += 1
        self.send({"type": "request", "id": rid, "op": op, "args": args})
        return rid

    def handle(self, msg: dict):
        t = msg.get("type")
        if t == "hello":
            gpu = ""
            try:
                import torch
                gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
            except Exception:
                gpu = "no torch"
            self.send({"type": "hello", "version": __version__, "matchers": ["pc", "xfeat", "xfeat*"], "gpu": gpu})
        elif t == "start":
            from .match import get
            from .online import OnlineStitcher
            self.args = msg
            try:
                matcher = get(msg.get("matcher", "pc"))
            except Exception as e:                       # no torch, no weights: the classical one
                self.send({"type": "log", "msg": f"matcher {msg.get('matcher')} unavailable ({e}); phase correlation"})
                matcher = get("pc")
            self.st = OnlineStitcher(msg["session"], matcher)
            Path(msg["out"]).mkdir(parents=True, exist_ok=True)
            self.send({"type": "log", "msg": f"started ({matcher.name})"})
        elif t == "frame":
            if self.st is None:
                self.send({"type": "error", "error": "frame before start"})
                return
            meta = dict(msg["meta"])
            meta.setdefault("id", self.n)
            path = Path(msg["path"])
            px = np.load(path)
            f = Frame(int(meta["id"]), meta, pixels=bayer_grey(px, str(meta.get("fmt", ""))))
            self.st.add(f)
            self.n += 1
            self._flags()
            if self.n % 10 == 0:
                g = self.st.graph
                self.send({"type": "status", "frames": len(g.nodes), "pairs_ok": sum(e.state == "ok" for e in g.edges),
                           "islands": g.stats.get("islands"), "backlash_um": g.stats.get("backlash_um"),
                           "soft": len(self.st.soft), "flags": len(self.st.flags)})
            if time.time() - self.t_last_preview > 5.0 and self.st.canvas is not None:
                self.st.canvas.save(Path(self.args["out"]) / "preview")
                self.t_last_preview = time.time()
                self.send({"type": "preview", "map": str(Path(self.args["out"]) / "preview")})
        elif t in ("pause", "resume"):
            self.paused = t == "pause"
        elif t in ("finish", "stop"):
            if self.st is None:
                return
            from . import report
            st = self.st.finish()
            out = Path(self.args["out"])
            if self.st.canvas is not None:
                self.st.canvas.save(out, doubt=[[k, why] for k, why in self.st.flags])
            rep = report.build(self.st)
            (out / "mstitchx_report.json").write_text(json.dumps(rep, indent=1, default=float))
            self.send({"type": "result", "map": str(out), "report": rep})
        elif t == "response":
            pass                                     # answers to our requests: logged by MControl
        elif t == "set":
            for k in ("solve_every", "preview_tiles"):
                if k in msg and self.st is not None:
                    setattr(self.st, k, msg[k])
        else:
            self.send({"type": "error", "error": f"unknown message type {t!r}"})

    def _flags(self):
        """new flags -> MControl: a frame placed by the stage alone or soft asks for its region again"""
        st = self.st
        for key, why in st.flags:
            if key in self.flagged:
                continue
            self.flagged.add(key)
            c = st.stage_of.get(key)
            if c is None:
                continue
            half = np.abs(st.M) @ np.array([st.w, st.h]) / 2
            region = [float(c[0] - half[0]), float(c[1] - half[1]), float(c[0] + half[0]), float(c[1] + half[1])]
            self.send({"type": "flag", "frame": key, "region": region, "reason": why})
            if "stage alone" in why or "soft" in why:
                self.request("reshoot", region=region, why=why)


def serve(inp, out):
    s = Server(out)
    for line in inp:
        line = line.strip()
        if not line:
            continue
        try:
            s.handle(json.loads(line))
        except Exception as e:                                   # keep serving; MControl decides
            s.send({"type": "error", "error": f"{type(e).__name__}: {e}"})
