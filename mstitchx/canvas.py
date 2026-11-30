"""The growing panorama: tiles and levels, always drawn from the original frames.

Canvas pixel (i, j) of level 0 is stage point (X0 + i s, Y1 - j s) (rows go down, stage y goes up; s the
camera's um/px). A tile is drawn by asking, for each of its pixels, which frame covers it (the one whose centre
is nearest: one frame per pixel, no averaging, so nothing is doubled or smeared) and sampling that frame at
u = c + M^-1 (X - x_k) - one resampling from the original, whatever the pose history. When the graph moves
frames, only the tiles they touch are marked dirty and drawn again from the originals. Levels > 0 are made by
halving the tile below (preview only; every measurement goes back to the frames).

Alongside: per tile the coverage (how many frames reach each pixel) and the provenance (which frame each pixel
came from), so any measurement across a seam can be traced to its frames and their poses."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .match.base import sample


class TiledCanvas:
    def __init__(self, M, frame_shape, um_per_px, tile=512, levels=4, lut=None):
        self.M = np.asarray(M, float)
        self.Minv = np.linalg.inv(self.M)
        self.h, self.w = frame_shape
        self.s = float(um_per_px)
        self.tile = tile
        self.levels = levels
        self.frames = {}          # key -> (image (float), x (um))
        self.soft = set()         # frames taken only where nothing else covers
        self.origin = None        # (X0, Y1)
        self.tiles = {}           # (level, ti, tj) -> (rgb uint8, owner int32)
        self.dirty = set()
        self.lut = lut            # (lo, hi) grey levels for 8 bit; set from the first frames
        self.half = np.abs(self.M) @ np.array([(self.w - 1) / 2, (self.h - 1) / 2])   # half extent in um

    # --- frames in and out
    def set_frame(self, key, img, x, soft=False):
        img = np.asarray(img, np.float32)
        if self.lut is None:
            lo, hi = np.percentile(img, [0.5, 99.8])
            self.lut = (float(lo), float(hi))
        if self.origin is None:
            self.origin = (x[0] - 4 * self.half[0], x[1] + 4 * self.half[1])
        old = self.frames.get(key)
        # half precision is plenty for drawing (the measurements never come from here) and halves the memory
        self.frames[key] = (img.astype(np.float16), np.asarray(x, float).copy())
        if soft:
            self.soft.add(key)
        self._mark(x)
        if old is not None and np.hypot(*(old[1] - x)) > 1e-6:
            self._mark(old[1])

    def move(self, key, x, min_um=0.0):
        img, x0 = self.frames[key]
        if np.hypot(*(np.asarray(x) - x0)) > min_um:
            self.frames[key] = (img, np.asarray(x, float).copy())
            self._mark(x0)
            self._mark(x)

    def _px(self, X, Y):
        return (X - self.origin[0]) / self.s, (self.origin[1] - Y) / self.s

    def _mark(self, x):
        i0, j0 = self._px(x[0] - self.half[0], x[1] + self.half[1])
        i1, j1 = self._px(x[0] + self.half[0], x[1] - self.half[1])
        for ti in range(int(np.floor(i0 / self.tile)), int(np.floor(i1 / self.tile)) + 1):
            for tj in range(int(np.floor(j0 / self.tile)), int(np.floor(j1 / self.tile)) + 1):
                self.dirty.add((ti, tj))

    # --- drawing
    def render_tile(self, ti, tj):
        T = self.tile
        jj, ii = np.mgrid[0:T, 0:T].astype(np.float64)
        X = self.origin[0] + (ti * T + ii) * self.s
        Y = self.origin[1] - (tj * T + jj) * self.s
        out = np.zeros((T, T), np.float32)
        own = np.full((T, T), -1, np.int32)
        cover = np.zeros((T, T), np.uint8)
        best = np.full((T, T), np.inf)
        bx0, bx1 = X.min(), X.max()
        by0, by1 = Y.min(), Y.max()
        for key, (img, x) in self.frames.items():
            if x[0] + self.half[0] < bx0 or x[0] - self.half[0] > bx1 or x[1] + self.half[1] < by0 or x[1] - self.half[1] > by1:
                continue
            du = self.Minv[0, 0] * (X - x[0]) + self.Minv[0, 1] * (Y - x[1])
            dv = self.Minv[1, 0] * (X - x[0]) + self.Minv[1, 1] * (Y - x[1])
            u = du + (self.w - 1) / 2
            v = dv + (self.h - 1) / 2
            inside = (u >= 0) & (v >= 0) & (u <= self.w - 1) & (v <= self.h - 1)
            if not inside.any():
                continue
            cover += inside
            dist = du * du / self.w ** 2 + dv * dv / self.h ** 2 + (10.0 if key in self.soft else 0.0)
            take = inside & (dist < best)
            if take.any():
                val, _ = sample(img, u[take], v[take])
                out[take] = val
                own[take] = key
                best[take] = dist[take]
        lo, hi = self.lut
        grey = np.clip((out - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
        self.tiles[(0, ti, tj)] = (grey, own, cover)
        return grey, own, cover

    def flush(self, max_tiles=None):
        """draw the dirty tiles (all, or at most max_tiles: a preview that runs behind skips, never queues)"""
        done = 0
        for t in sorted(self.dirty):
            self.render_tile(*t)
            self.dirty.discard(t)
            done += 1
            if max_tiles and done >= max_tiles:
                break
        return done

    def coverage_gaps(self, area):
        """share of the area (x0, y0, x1, y1 um) no frame covers (from the drawn tiles)"""
        tot = gap = 0
        for (lv, ti, tj), (g, own, cov) in self.tiles.items():
            T = self.tile
            jj, ii = np.mgrid[0:T, 0:T]
            X = self.origin[0] + (ti * T + ii) * self.s
            Y = self.origin[1] - (tj * T + jj) * self.s
            m = (X >= area[0]) & (X <= area[2]) & (Y >= area[1]) & (Y <= area[3])
            tot += m.sum()
            gap += (m & (cov == 0)).sum()
        return gap / max(tot, 1)

    # --- out
    def save(self, folder, doubt=None):
        """an MStitch-compatible map (manifest.json + tiles/*.png, RGBA: transparent where nothing), plus
        provenance (owner of every pixel) and coverage, for MControl and for measurements"""
        from PIL import Image
        folder = Path(folder)
        (folder / "tiles").mkdir(parents=True, exist_ok=True)
        self.flush()
        keys = [k for k in self.tiles if k[0] == 0]
        if not keys:
            return folder
        ti0 = min(k[1] for k in keys)
        tj0 = min(k[2] for k in keys)
        ti1 = max(k[1] for k in keys)
        tj1 = max(k[2] for k in keys)
        names = []
        for (_, ti, tj) in sorted(keys):
            g, own, cov = self.tiles[(0, ti, tj)]
            if (own < 0).all():
                continue
            rgba = np.dstack([g, g, g, np.where(own >= 0, 255, 0).astype(np.uint8)])
            name = f"tiles/{tj - tj0}_{ti - ti0}.png"
            Image.fromarray(rgba, "RGBA").save(folder / name)
            np.save(folder / f"tiles/{tj - tj0}_{ti - ti0}.owner.npy", own)
            names.append({"file": name, "x": (ti - ti0) * self.tile, "y": (tj - tj0) * self.tile})
        X0 = self.origin[0] + ti0 * self.tile * self.s
        Y1 = self.origin[1] - tj0 * self.tile * self.s
        W, H = (ti1 - ti0 + 1) * self.tile, (tj1 - tj0 + 1) * self.tile
        man = {"size": [W, H], "level": 0, "origin": [0.0, 0.0], "um_per_px": self.s,
               # MStitch's convention: canvas pixel k at k
               "stage_from_px": [[self.s, 0.0, X0], [0.0, -self.s, Y1]], "tile": self.tile, "tiles": names,
               "made_by": "mstitchx", "one_frame_per_pixel": True}
        if doubt:
            man["doubt"] = doubt
        (folder / "manifest.json").write_text(json.dumps(man, indent=1))
        return folder
