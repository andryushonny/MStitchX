"""The live camera on the map: where the picture the camera shows now really is on a map MStitchX made.

MControl draws the camera's rectangle where the stage says. The stage misses (no encoder, backlash, ~1 um
repeatability), so the picture inside the rectangle and the map under it can disagree. Here the live frame is
matched (the same matcher as the stitching: network + phase correlation + Gauss-Newton, on the card) with the
map's frames round the stage position; their places on the map give the live frame's: `picture_um`. MControl
then draws the rectangle there - the camera's picture and the map always agree - and shows how far the stage
was off.

    picture_um    where the camera's centre is on the map (the map's stage um)
    stage_um      where the stage said it is
    predicted_um  the stage corrected by how far off it was round here during the scan (local)
    offset_um     picture - stage: what the rectangle moves by
    residual_um   picture - predicted: what is left once the scan's own stage errors are known (backlash...)
    spread_um     how far the separate matches (one per map frame) disagree: the measurement's own check
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .record import Recording


class Live:
    def __init__(self, rec_dir, run_dir, matcher="neural", profile=None):
        from .match import get
        run_dir = Path(run_dir)
        pp = run_dir / "mstitchx_poses.json"
        if not pp.exists():
            pp = run_dir / "poses.json"
        poses = json.loads(pp.read_text())
        rec = Recording.open(rec_dir, profile, matrix=poses["M"])
        self.M = np.asarray(poses["M"], float)
        self.Minv = np.linalg.inv(self.M)
        self.w, self.h = int(poses["w"]), int(poses["h"])
        self.s = float(np.sqrt(abs(np.linalg.det(self.M))))
        fl = pp.with_name("flat.npy")
        self.flat = np.load(fl) if fl.exists() else None
        by = {f.id: f for f in rec.frames}
        self.frames = {p["id"]: by[p["id"]] for p in poses["frames"] if p["id"] in by}
        self.x = {p["id"]: np.asarray(p["x"], float) for p in poses["frames"] if p["id"] in self.frames}
        self.st = {p["id"]: np.asarray(p["s"], float) for p in poses["frames"] if p["id"] in self.frames}
        self.keys = np.array(list(self.x))
        self.S = np.array([self.st[k] for k in self.keys])
        sig = rec.session.get("stage", {}).get("reported_sigma_um", 1.5)
        self.radius_px = (4 * sig + 2.0) / self.s
        try:
            self.matcher = get(matcher)
        except Exception:
            self.matcher = get("pc")
        self.engine = hasattr(self.matcher, "match_many")
        if self.engine:
            self.matcher.store.load = self._grey
        self.live_key = -1
        self.cache = {}

    def _grey(self, key):
        img = self.frames[key].image(keep=False).astype(np.float32)
        if self.flat is not None and self.flat.shape == img.shape:
            img = img / np.maximum(self.flat, 0.05)
        return img

    def register(self, img, stage_xy, near_n: int = 4) -> dict:
        stage = np.asarray(stage_xy, float)[:2]
        img = np.asarray(img, np.float32)
        if self.flat is not None and self.flat.shape == img.shape:
            img = img / np.maximum(self.flat, 0.05)
        out = {"stage_um": stage.tolist(), "ok": False}
        if not len(self.keys):
            return out | {"why": "no frames"}
        dist = np.hypot(*(self.S - stage).T)
        order = np.argsort(dist)
        # the stage's own error round here, from the scan
        loc = order[:8]
        o = np.median(np.array([self.x[k] - self.st[k] for k in self.keys[loc]]), axis=0)
        pred = stage + o
        out["predicted_um"] = pred.tolist()
        fov = np.abs(self.M) @ np.array([self.w, self.h])
        cand = [k for k in self.keys[order[:24]] if abs(self.x[k][0] - pred[0]) < 0.6 * fov[0] and abs(self.x[k][1] - pred[1]) < 0.6 * fov[1]][:near_n]
        if not cand:
            return out | {"why": "the camera is off the map"}
        self.live_key -= 1
        lk = self.live_key
        jobs = [(int(k), lk, "live", self.Minv @ (pred - self.x[k]), self.radius_px) for k in cand]
        if self.engine:
            self.matcher.add_frame(lk, img)
            res = self.matcher.match_many(jobs)
        else:
            res = []
            for k, _, kind, prior, rad in jobs:
                A = self.cache.get(k)
                if A is None:
                    A = self.cache[k] = self._grey(k)
                res.append((k, lk, self.matcher.match(A, img, prior, rad), kind))
        pts, wts, nccs = [], [], []
        for k, _, m, _ in res:
            if not m.ok:
                continue
            pts.append(self.x[k] + self.M @ np.asarray(m.d, float))
            C = self.M @ np.asarray(m.cov) @ self.M.T
            wts.append(1.0 / max(np.trace(C), 1e-8))
            nccs.append(m.ncc)
        if not pts:
            return out | {"why": "no map frame matched the live picture", "pairs": 0}
        pts, wts = np.array(pts), np.array(wts)
        pic = (pts * wts[:, None]).sum(0) / wts.sum()
        return out | {"ok": True, "picture_um": pic.tolist(), "offset_um": (pic - stage).tolist(),
                      "residual_um": (pic - pred).tolist(), "pairs": int(len(pts)),
                      "spread_um": float(np.max(np.hypot(*(pts - pic).T))), "ncc": float(np.mean(nccs)),
                      "frames": [int(k) for k in cand]}
