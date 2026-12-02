"""The growing panorama: tiles, always drawn from the original frames, in colour, objects whole.

Resolution: half the camera's (each 2x2 Bayer cell is one map pixel: its exact colour, nothing interpolated -
as MStitch's quality maps and MControl's own pictures); colour as the sensor gave it (8 bit, white balance left
to the viewer, as everywhere in MControl), divided by the flat field, times one scalar gain per frame (the
lamp's and exposure's drift, measured on the overlaps): nothing else is done to a pixel - no blending, no
smoothing, so no halo, no ghost, no invented edge.

Canvas pixel (i, j) is stage point (X0 + (i + 1/2) s, Y1 - (j + 1/2) s). Which frame a pixel comes from:
    1. an object (cross, crystal, dirt: `objects.Registry`) some frame sees whole: from that frame, all of it
       (never cut by a seam, never drawn twice);
    2. elsewhere the frame whose centre is nearest (one frame per pixel: seams run through bare substrate
       between objects, where a hard seam of gain-matched frames does not show).
The frame is sampled at u = c + M^-1 (X - x_k): one resampling from the original, whatever the pose history;
when the graph moves frames, only the tiles they touch are drawn again.

Alongside each tile: the provenance (which frame each pixel came from) and the coverage, so any measurement
across a seam can be traced to its frames and their poses."""
from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np


def colour_half(raw: np.ndarray, fmt: str = "", bits: int | None = None) -> np.ndarray:
    """sensor pixels -> half-resolution RGB (float32, 8-bit units): a Bayer cell's own R, mean G, B; a mono
    frame's 2x2 mean in all three"""
    raw = np.asarray(raw)
    if raw.ndim == 3:                                         # already colour (an image): 2x2 means
        h, w = raw.shape[0] // 2, raw.shape[1] // 2
        return raw[:2 * h, :2 * w].reshape(h, 2, w, 2, -1).mean((1, 3))[..., :3].astype(np.float32)
    if bits is None:
        bits = 8 if raw.dtype == np.uint8 else 16 if raw.max() > 4095 else 12
    k = 2.0 ** -(max(int(bits), 8) - 8)
    a = raw.astype(np.float32) * k
    h, w = a.shape[0] // 2, a.shape[1] // 2
    a = a[:2 * h, :2 * w]
    pat = fmt[6:8] if fmt.startswith("bayer") else ""
    at = {"rg": ((0, 0), (1, 1)), "gr": ((1, 0), (0, 1)), "gb": ((0, 1), (1, 0)), "bg": ((1, 1), (0, 0))}.get(pat)
    if at is None:
        g = a.reshape(h, 2, w, 2).mean((1, 3))
        return np.dstack([g, g, g])
    (rx, ry), (bx, by) = at
    R = a[ry::2, rx::2]
    B = a[by::2, bx::2]
    G = 0.5 * (a[ry::2, 1 - rx::2] + a[1 - ry::2, rx::2])
    return np.dstack([R, G, B])


class TiledCanvas:
    def __init__(self, M, frame_shape, um_per_px, tile=512, load=None, cache=48, registry=None, **_):
        self.M = np.asarray(M, float)
        self.Minv = np.linalg.inv(self.M)
        self.h, self.w = frame_shape
        self.s = 2.0 * float(um_per_px)            # a map pixel: one Bayer cell
        self.tile = tile
        self.load = load                           # key -> half-res RGB (colour_half, flat-fielded)
        self.cache: OrderedDict = OrderedDict()
        self.cache_n = cache
        self.frames = {}                           # key -> centre (um)
        self.gain = {}                             # key -> scalar
        self.soft = set()                          # frames taken only where nothing else covers
        self.registry = registry                   # objects.Registry or None
        self.grey = False                          # a draft: saved as grey (one channel), a third of the room
        self.gpu = None                            # gpu.render.GpuRender: tiles drawn on the card
        self.origin = None                         # (X0, Y1)
        self.tiles = {}                            # (level, ti, tj) -> (rgb uint8 HxWx3, owner int, cover)
        self.dirty = set()
        self.half = np.abs(self.M) @ np.array([(self.w - 1) / 2, (self.h - 1) / 2])   # half extent in um

    # --- frames in and out
    def set_frame(self, key, img=None, x=None, soft=False):
        """img: the frame's half-res colour (or None: read through `load` when drawn)"""
        if img is not None:
            img = np.asarray(img, np.float32)
            if img.ndim == 2:                       # a grey full-resolution frame (tests, plain images)
                img = colour_half(img, "", 8 if img.max() <= 255 else 12)
            self._keep(key, img)
        if self.origin is None:
            self.origin = (x[0] - 4 * self.half[0], x[1] + 4 * self.half[1])
        old = self.frames.get(key)
        self.frames[key] = np.asarray(x, float).copy()
        if soft:
            self.soft.add(key)
        self._mark(x)
        if old is not None and np.hypot(*(old - x)) > 1e-6:
            self._mark(old)

    def _keep(self, key, img):
        self.cache[key] = img.astype(np.float16)
        self.cache.move_to_end(key)
        while len(self.cache) > self.cache_n and self.load is not None:
            self.cache.popitem(last=False)

    def _img(self, key):
        im = self.cache.get(key)
        if im is None:
            im = np.asarray(self.load(key), np.float32)
            self._keep(key, im)
        else:
            self.cache.move_to_end(key)
        return im

    def move(self, key, x, min_um=0.0):
        x0 = self.frames[key]
        if np.hypot(*(np.asarray(x) - x0)) > min_um:
            self.frames[key] = np.asarray(x, float).copy()
            self._mark(x0)
            self._mark(x)

    def set_gains(self, gains: dict, min_change=0.003):
        for k, g in gains.items():
            if k in self.frames and abs(self.gain.get(k, 1.0) - g) > min_change:
                self.gain[k] = float(g)
                self._mark(self.frames[k])

    def mark_box(self, box):
        """a stage box (x0, y0, x1, y1 um) to draw again (objects whose owner changed)"""
        i0, j0 = self._px(box[0], box[3])
        i1, j1 = self._px(box[2], box[1])
        for ti in range(int(np.floor(i0 / self.tile)), int(np.floor(i1 / self.tile)) + 1):
            for tj in range(int(np.floor(j0 / self.tile)), int(np.floor(j1 / self.tile)) + 1):
                self.dirty.add((ti, tj))

    def _px(self, X, Y):
        return (X - self.origin[0]) / self.s, (self.origin[1] - Y) / self.s

    def _mark(self, x):
        self.mark_box((x[0] - self.half[0], x[1] - self.half[1], x[0] + self.half[0], x[1] + self.half[1]))

    # --- drawing
    def _uv(self, key, X, Y):
        x = self.frames[key]
        du = self.Minv[0, 0] * (X - x[0]) + self.Minv[0, 1] * (Y - x[1])
        dv = self.Minv[1, 0] * (X - x[0]) + self.Minv[1, 1] * (Y - x[1])
        return du + (self.w - 1) / 2, dv + (self.h - 1) / 2, du, dv

    def render_tile(self, ti, tj):
        if self.gpu is not None:
            rgb, own, cover = self.gpu.render(self, ti, tj)
            self.tiles[(0, ti, tj)] = (rgb, own, cover)
            return rgb, own, cover
        T = self.tile
        jj, ii = np.mgrid[0:T, 0:T].astype(np.float64)
        X = self.origin[0] + (ti * T + ii + 0.5) * self.s
        Y = self.origin[1] - (tj * T + jj + 0.5) * self.s
        own = np.full((T, T), -1, np.int64)
        cover = np.zeros((T, T), np.uint8)
        best = np.full((T, T), np.inf)
        bx0, bx1, by0, by1 = X.min(), X.max(), Y.min(), Y.max()
        near = [k for k, x in self.frames.items() if not (x[0] + self.half[0] < bx0 or x[0] - self.half[0] > bx1
                                                          or x[1] + self.half[1] < by0 or x[1] - self.half[1] > by1)]
        for key in near:
            u, v, du, dv = self._uv(key, X, Y)
            inside = (u >= 0) & (v >= 0) & (u <= self.w - 1) & (v <= self.h - 1)
            if not inside.any():
                continue
            cover += inside
            dist = du * du / self.w ** 2 + dv * dv / self.h ** 2 + (10.0 if key in self.soft else 0.0)
            take = inside & (dist < best)
            own[take] = key
            best[take] = dist[take]
        # objects seen whole: all of each from its owner
        if self.registry is not None:
            for g in self.registry.groups:
                if g.owner is None or g.box[2] < bx0 or g.box[0] > bx1 or g.box[3] < by0 or g.box[1] > by1:
                    continue
                k, j = g.owner
                if k not in self.frames:
                    continue
                o = self.registry.per_frame[k][j]
                sel = (X >= g.box[0] - self.s) & (X <= g.box[2] + self.s) & (Y >= g.box[1] - self.s) & (Y <= g.box[3] + self.s)
                if not sel.any():
                    continue
                u, v, _, _ = self._uv(k, X[sel], Y[sel])
                mx = np.floor((u - o.box[0]) / 2).astype(int)
                my = np.floor((v - o.box[1]) / 2).astype(int)
                mh, mw = o.mask.shape
                ok = (mx >= 0) & (my >= 0) & (mx < mw) & (my < mh)
                hit = np.zeros(ok.shape, bool)
                hit[ok] = o.mask[my[ok], mx[ok]]
                idx = np.flatnonzero(sel.ravel())[hit]
                own.ravel()[idx] = k
        out = np.zeros((T, T, 3), np.float32)
        for key in np.unique(own[own >= 0]):
            key = int(key)
            m = own == key
            u, v, _, _ = self._uv(key, X[m], Y[m])
            img = self._img(key)
            # map u (full-res px) to the half-res cell grid: cell c covers pixels 2c, 2c + 1 (centre 2c + 0.5)
            cu = np.clip((u - 0.5) / 2, 0, img.shape[1] - 1.000001)
            cv = np.clip((v - 0.5) / 2, 0, img.shape[0] - 1.000001)
            x0, y0 = np.floor(cu).astype(int), np.floor(cv).astype(int)
            x1, y1 = np.minimum(x0 + 1, img.shape[1] - 1), np.minimum(y0 + 1, img.shape[0] - 1)
            ax, ay = (cu - x0)[:, None], (cv - y0)[:, None]
            val = ((img[y0, x0] * (1 - ax) + img[y0, x1] * ax) * (1 - ay) + (img[y1, x0] * (1 - ax) + img[y1, x1] * ax) * ay)
            out[m] = val * self.gain.get(key, 1.0)
        rgb = np.clip(np.round(out), 1, 255).astype(np.uint8)
        rgb[own < 0] = 0
        self.tiles[(0, ti, tj)] = (rgb, own, cover)
        return rgb, own, cover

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
            X = self.origin[0] + (ti * T + ii + 0.5) * self.s
            Y = self.origin[1] - (tj * T + jj + 0.5) * self.s
            m = (X >= area[0]) & (X <= area[2]) & (Y >= area[1]) & (Y <= area[3])
            tot += m.sum()
            gap += (m & (cov == 0)).sum()
        return gap / max(tot, 1)

    # --- out
    def save(self, folder, doubt=None, extra=None):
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
            rgb, own, cov = self.tiles[(0, ti, tj)]
            if (own < 0).all():
                continue
            alpha = np.where(own >= 0, 255, 0).astype(np.uint8)
            name = f"tiles/{tj - tj0}_{ti - ti0}.png"
            if self.grey:
                lum = np.clip(np.round(rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)), 1, 255).astype(np.uint8)
                Image.fromarray(np.dstack([lum, alpha]), "LA").save(folder / name, optimize=False, compress_level=6)
            else:
                Image.fromarray(np.dstack([rgb, alpha]), "RGBA").save(folder / name, compress_level=6)
            # the frame each pixel came from, compressed (whole patches of one frame: some 100 times smaller; the
            # plain int64 array was 1 MB a tile, more than the picture itself)
            np.savez_compressed(folder / f"tiles/{tj - tj0}_{ti - ti0}.owner.npz", owner=own.astype(np.int32))
            names.append({"file": name, "x": (ti - ti0) * self.tile, "y": (tj - tj0) * self.tile})
        X0 = self.origin[0] + ti0 * self.tile * self.s
        Y1 = self.origin[1] - tj0 * self.tile * self.s
        W, H = (ti1 - ti0 + 1) * self.tile, (tj1 - tj0 + 1) * self.tile
        man = {"size": [W, H], "level": 1, "origin": [0.0, 0.0], "um_per_px": self.s,
               # MStitch's convention: the matrix takes pixel k's centre at k (here that centre is X0 + (k + 1/2) s)
               "stage_from_px": [[self.s, 0.0, X0 + 0.5 * self.s], [0.0, -self.s, Y1 - 0.5 * self.s]], "tile": self.tile, "tiles": names,
               "made_by": "mstitchx", "one_frame_per_pixel": True,
               "colour": "grey (draft)" if self.grey else "sensor RGB, flat-fielded, gain per frame", "grey": bool(self.grey),
               "seams": "objects whole from one frame; elsewhere the nearest frame centre"}
        if self.registry is not None:
            man["objects"] = self.registry.stats()
        if doubt:
            man["doubt"] = doubt
        if extra:
            man.update(extra)
            if extra.get("stage_to_drawing_fitted"):
                A = np.vstack([np.asarray(man["stage_from_px"], float), [0, 0, 1]])
                D = np.vstack([np.asarray(extra["stage_to_drawing_fitted"], float), [0, 0, 1]])
                man["drawing_from_px"] = (D @ A)[:2].tolist()
        (folder / "manifest.json").write_text(json.dumps(man, indent=1))
        return folder
