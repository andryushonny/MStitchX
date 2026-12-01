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
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import __version__
from .record import Frame, bayer_grey  # noqa: F401 (bayer_grey: kept importable here)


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
        # frames are read from disk ahead (two threads) and stitched by one worker: the channel keeps reading
        # (pause, finish, settings) while the card works
        self.q: queue.Queue = queue.Queue()
        self.io = ThreadPoolExecutor(max_workers=2)
        self.worker = None
        self.t_frames = []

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
            from .match import NAMES
            self.send({"type": "hello", "version": __version__, "matchers": NAMES, "gpu": gpu})
        elif t == "start":
            from .match import get
            from .online import OnlineStitcher
            self.args = msg
            try:
                matcher = get(msg.get("matcher", "neural"))
            except Exception as e:                       # no torch, no weights: the classical one
                self.send({"type": "log", "msg": f"matcher {msg.get('matcher')} unavailable ({type(e).__name__}: {e}); phase correlation"})
                matcher = get("pc")
            self.st = OnlineStitcher(msg["session"], matcher)
            Path(msg["out"]).mkdir(parents=True, exist_ok=True)
            self.send({"type": "log", "msg": f"started ({matcher.name}, {getattr(matcher, 'info', {}).get('device', 'cpu')})"})
        elif t == "frame":
            if self.st is None:
                self.send({"type": "error", "error": "frame before start"})
                return
            meta = dict(msg["meta"])
            meta.setdefault("id", self.n)
            self.n += 1
            f = Frame(int(meta["id"]), meta, path=Path(msg["path"]))
            self.q.put((f, self.io.submit(f.image)))
            if self.worker is None:
                self.worker = threading.Thread(target=self._work, daemon=True)
                self.worker.start()
        elif t == "retake?":
            # after the snake: which frames to take again on the pass back (answered in order, after every frame
            # sent before this question is stitched)
            if self.st is None:
                self.send({"type": "retake", "frames": []})
                return
            if self.worker is None:
                self._answer_retake()
            else:
                self.q.put(("retake?", None))
        elif t in ("pause", "resume"):
            self.paused = t == "pause"
        elif t in ("finish", "stop"):
            if self.st is None:
                return
            if self.worker is not None:
                self.q.put(None)
                self.worker.join()
                self.worker = None
            from . import report
            self.send({"type": "status", "stage": "solving", "frames": len(self.st.graph.nodes)})
            st = self.st.finish()
            self._flags()
            self.send({"type": "status", "stage": "map", "frames": len(self.st.graph.nodes)})
            out = Path(self.args["out"])
            if self.st.canvas is not None:
                self.st.canvas.save(out, doubt=[[k, why] for k, why in self.st.flags], extra=report.manifest_extra(self.st))
            rep = report.build(self.st)
            (out / "mstitchx_report.json").write_text(json.dumps(rep, indent=1, default=float))
            from .slice import save_poses
            save_poses(self.st, out / "mstitchx_poses.json")
            self.send({"type": "status", "stage": "explain", "frames": len(self.st.graph.nodes)})
            try:
                from .explain import report as explain_report
                explain_report(self.st, out / "explain")
            except Exception as e:
                self.send({"type": "log", "msg": f"explain pictures not made: {e}"})
            self.send({"type": "result", "map": str(out), "report": rep})
        elif t == "load":
            # a map MStitchX made before, for the live camera: its frames (MControl's scan folder) and poses
            from .live import Live
            self.live = Live(msg["rec"], msg["map"], msg.get("matcher", "neural"), msg.get("profile"))
            self.send({"type": "loaded", "map": msg["map"], "frames": len(self.live.keys),
                       "matcher": getattr(self.live.matcher, "name", "?")})
        elif t == "live":
            # the camera's picture now: where it is on the map
            live = getattr(self, "live", None)
            if live is None and self.st is not None and self.args.get("out"):
                out = Path(self.args["out"])
                if (out / "mstitchx_poses.json").exists():
                    from .live import Live
                    live = self.live = Live(self.args["rec"], out, getattr(self.st.matcher, "name", "neural").split("@")[0])
            if live is None:
                self.send({"type": "live", "ok": False, "why": "no map loaded", "seq": msg.get("meta", {}).get("seq")})
                return
            meta = dict(msg.get("meta", {}))
            f = Frame(-1, meta, path=Path(msg["path"]))
            r = live.register(f.image(keep=False), meta.get("xyz_um", [0, 0])[:2])
            r["seq"] = meta.get("seq")
            self.send({"type": "live", **r})
        elif t == "response":
            pass                                     # answers to our requests: logged by MControl
        elif t == "set":
            for k in ("solve_every", "preview_tiles"):
                if k in msg and self.st is not None:
                    setattr(self.st, k, msg[k])
        else:
            self.send({"type": "error", "error": f"unknown message type {t!r}"})

    def _work(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            f, fut = item
            if f == "retake?":
                self._answer_retake()
                continue
            try:
                fut.result()                         # pixels read (kept on the frame until stitched)
                self.st.add(f)
            except Exception as e:
                self.send({"type": "error", "error": f"frame {f.id}: {type(e).__name__}: {e}"})
                continue
            self._flags()
            done = len(self.st.graph.nodes)
            if done and done % 25 == 0 and done != getattr(self, "_logged_at", 0):
                self._logged_at = done
                self._log_summary(f"{done} frames")
            if done % 5 == 0:
                g = self.st.graph
                m = self.st.matcher
                self.send({"type": "status", "stage": "frames", "frames": done, "behind": self.q.qsize(),
                           "pairs_ok": sum(e.state == "ok" for e in g.edges), "islands": g.stats.get("islands"),
                           "backlash_um": g.stats.get("backlash_um"), "backlash_um_by_axis": g.stats.get("backlash_um_by_axis"),
                           "tracks": g.stats.get("tracks"), "frame_interval_s": self.st.dt,
                           "s_per_frame": round(self.st.t_match / max(done, 1), 3),
                           "matcher": getattr(m, "name", "?"), "device": getattr(m, "info", {}).get("device", "cpu"),
                           "network": getattr(m, "stats", None), "soft": len(self.st.soft), "flags": len(self.st.flags)})
            if time.time() - self.t_last_preview > 5.0 and self.st.canvas is not None:
                self.st.canvas.save(Path(self.args["out"]) / "preview")
                self.t_last_preview = time.time()
                self.send({"type": "preview", "map": str(Path(self.args["out"]) / "preview")})

    def _answer_retake(self):
        self.st.solve()
        w = self.st.wanted()
        self._log_summary("after the snake" if not self.st.retakes else "after the pass back")
        self.send({"type": "retake", "frames": w})

    def _log_summary(self, when):
        """one line for the operator's log: how well the stitch goes"""
        s = self.st.summary()
        n = max(s["frames"], 1)
        bm = ", ".join(f"{k} {v}" for k, v in sorted(s["by_method"].items())) or "-"
        line = (f"{when}: {s['held']}/{s['frames']} held by pictures ({100 * s['held'] / n:.0f} %), "
                f"{s['stage_only']} on the stage alone, {s['soft']} soft"
                + (f", {s['replaced']} replaced by retakes" if s["replaced"] else "")
                + f"; pairs {s['pairs_ok']} accepted ({bm}), {s['pairs_rejected']} rejected; islands {s['islands']}"
                + (f"; pairs agree to {s['rms_um']:.3f} um rms" if isinstance(s.get("rms_um"), (int, float)) else "")
                + (f"; crosses {s['crosses']}" if s.get("crosses") else "")
                + f"; {s['s_prep'] + s['s_match']:.2f} s/frame (prep {s['s_prep']:.2f}, match {s['s_match']:.2f}), solves {s['s_solve']:.0f} s, {self.q.qsize()} behind")
        self.send({"type": "log", "msg": line})

    def _flags(self):
        """new flags -> MControl: a frame placed by the stage alone or soft asks for its region again; exposure
        out of range asks for another exposure"""
        st = self.st
        while st.requests:
            op, args = st.requests.pop(0)
            if op != "reshoot":
                self.request(op, **args)
        # a frame still tied to nothing when two rows' worth of frames came after it: its region again
        flagged = {k for k, _ in st.flags}
        for k in st.unheld(older_than=40):
            if k not in flagged:
                st.flags.append((k, "no pair accepted: placed by the stage alone"))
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
            # no "reshoot" asked: MControl takes these again itself on the pass back along the snake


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
