"""Frames and telemetry on disk, enough to process a scan again from scratch.

    <rec>/session.json      what was set up: camera (size, bits, um/px, axes), calibration, plan, versions
    <rec>/frames.jsonl      one line per frame (schema below), in arrival order
    <rec>/frames/<id>.npy   the frame's pixels as the camera gave them (uint8 / uint16, grey or Bayer)
    <rec>/telemetry.jsonl   the stage: one line per move segment {t0_ns, t1_ns, from_um, to_um, source}
    <rec>/events.jsonl      everything else: drops, pauses, reshoot requests, exposure changes

A frame line:
    id            int, unique in the recording
    t_exp_start   ns, server clock (from the camera's own clock where it has one)
    t_exp_end     ns
    t_got         ns, when it reached the application (kept apart: it is not when it was taken)
    xyz_um        [x, y, z] where the stage was at mid-exposure
    xyz_source    "commanded-model" (sum of steps sent, interpolated in time), "encoder", "trigger"
    xyz_sigma_um  how far that can be off (1 sigma), from calibration
    moving        the stage moved during the exposure
    exp_us, gain  camera settings
    row, dir, pass, col   snake row, +1 (X+) / -1 (X-), pass number, index in the row
    z_um, focus   z and the focus score, if known
    optics        objective name and calibration id
    truth_um      simulator only: where the frame really was (never read by the stitcher)
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def bayer_grey(px: np.ndarray, fmt: str) -> np.ndarray:
    """A Bayer mosaic to grey at full resolution: the 3x3 binomial filter averages each 2x2 colour quad's
    neighbourhood (luminance without the mosaic's checkerboard). Anything else as it is."""
    if not fmt.startswith("bayer"):
        return px
    g = np.asarray(px, np.float32)
    k = np.array([1.0, 2.0, 1.0], np.float32) / 4
    p = np.pad(g, 1, mode="reflect")
    g = k[0] * p[:-2] + k[1] * p[1:-1] + k[2] * p[2:]
    g = k[0] * g[:, :-2] + k[1] * g[:, 1:-1] + k[2] * g[:, 2:]
    return g


@dataclass
class Frame:
    id: int
    meta: dict
    pixels: np.ndarray | None = None
    path: Path | None = None

    def image(self, keep: bool = True) -> np.ndarray:
        """grey pixels (a Bayer mosaic made grey at full resolution); keep=False: read from disk, not cached"""
        if self.pixels is not None:
            return self.pixels
        px = bayer_grey(np.load(self.path), str(self.meta.get("fmt", "")))
        if keep:
            self.pixels = px
        return px

    def forget(self):
        """drop the pixels held in memory, if the file can give them again"""
        if self.path is not None:
            self.pixels = None

    @property
    def xy(self) -> np.ndarray:
        return np.asarray(self.meta["xyz_um"][:2], float)


class Writer:
    """Appends frames and telemetry as they come (thread-safe); nothing is ever rewritten."""

    def __init__(self, folder, session: dict):
        self.folder = Path(folder)
        (self.folder / "frames").mkdir(parents=True, exist_ok=True)
        (self.folder / "session.json").write_text(json.dumps(session, indent=1))
        self._lock = threading.Lock()
        self._f = open(self.folder / "frames.jsonl", "a")
        self._t = open(self.folder / "telemetry.jsonl", "a")
        self._e = open(self.folder / "events.jsonl", "a")

    def frame(self, meta: dict, pixels: np.ndarray) -> Path:
        p = self.folder / "frames" / f"{int(meta['id']):07d}.npy"
        np.save(p, pixels)
        with self._lock:
            self._f.write(json.dumps(meta) + "\n")
            self._f.flush()
        return p

    def telemetry(self, seg: dict):
        with self._lock:
            self._t.write(json.dumps(seg) + "\n")
            self._t.flush()

    def event(self, ev: dict):
        with self._lock:
            self._e.write(json.dumps(ev) + "\n")
            self._e.flush()

    def close(self):
        for f in (self._f, self._t, self._e):
            f.close()


@dataclass
class Recording:
    folder: Path
    session: dict
    frames: list = field(default_factory=list)
    telemetry: list = field(default_factory=list)
    events: list = field(default_factory=list)

    @classmethod
    def open(cls, folder) -> "Recording":
        folder = Path(folder)
        ses = json.loads((folder / "session.json").read_text())

        def lines(name):
            p = folder / name
            return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
        fr = [Frame(m["id"], m, path=folder / "frames" / f"{int(m['id']):07d}.npy") for m in lines("frames.jsonl")]
        return cls(folder, ses, fr, lines("telemetry.jsonl"), lines("events.jsonl"))

    def replay(self, speed: float = 0.0, drop: float = 0.0, seed: int = 0):
        """Frames in order, as a live stream would bring them: speed 0 as fast as they can be taken, else that
        many times real time (by t_got); drop: the share lost on the way (a stream that misses frames)."""
        import time
        rng = np.random.default_rng(seed)
        t_prev = None
        for f in self.frames:
            if drop and rng.random() < drop:
                continue
            if speed > 0 and t_prev is not None:
                time.sleep(max(0.0, (f.meta["t_got"] - t_prev) / 1e9 / speed))
            t_prev = f.meta["t_got"]
            yield f
