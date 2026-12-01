"""Objects in a frame - crosses, crystals, dirt: anything that stands out of the substrate - and which frame owns
each object on the map.

Per frame (`find`): the grey frame at half resolution, its slow background taken out (blur of ~20 um), what
stands out by more than `k` noise sigmas (robust), closed, split into connected parts; tiny parts dropped. Each
object: its box and mask in the frame's full-resolution pixels (grown by a margin: the seam must run through
substrate, not along an edge), and whether it lies whole inside the frame (not touching its border).

On the map (`Registry`): the objects of all frames placed in stage um by their frames' poses; those that are the
same physical object (boxes overlapping) are one. Its owner: among the frames that see it whole, the one where it
sits farthest from the border. The canvas takes every pixel of an owned object from its owner: an object is
never cut by a seam and never drawn twice. An object no frame sees whole (larger than a frame, or at the scan's
edge) is reported: it is cut by seams as before.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _blur(img, sigma):
    h, w = img.shape
    p = int(3 * sigma) + 1
    a = np.pad(img, p, mode="reflect")
    H, W = a.shape
    fy, fx = np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None, :]
    g = np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))
    return np.fft.irfft2(np.fft.rfft2(a) * g, s=a.shape)[p:p + h, p:p + w]


@dataclass
class Obj:
    box: tuple            # full-res frame px: x0, y0, x1, y1 (grown)
    mask: np.ndarray      # bool, half resolution, over the grown box
    whole: bool           # inside the frame, not touching its border
    area_px: int          # full-resolution pixels (not grown)
    centre: tuple         # full-res px


def find(grey: np.ndarray, um_per_px: float, k: float = 3.5, min_um2: float = 0.15, margin_um: float = 1.0,
         bg_um: float = 20.0) -> list[Obj]:
    from scipy import ndimage
    g = np.asarray(grey, np.float32)
    h, w = g.shape
    hh, ww = h // 2, w // 2
    g2 = g[:2 * hh, :2 * ww].reshape(hh, 2, ww, 2).mean((1, 3))
    s2 = 2 * um_per_px                                       # um per half-res px
    d = g2 - _blur(g2, max(2.0, bg_um / s2))
    db = _blur(d, 1.0)                                       # a little smoothing: noise down, objects stay
    sig = 1.4826 * float(np.median(np.abs(db - np.median(db)))) + 1e-9
    core = np.abs(db - np.median(db)) > k * sig
    core = ndimage.binary_opening(core)                      # single noisy pixels out
    grow = max(1, int(round(margin_um / s2)))
    # grown before labelling: the parts of one object (a cross's arms, a crystal's facets) join into one, and
    # the seam keeps margin_um away from every edge
    m = ndimage.binary_dilation(core, iterations=grow)
    return from_masks(core, m, um_per_px, min_um2)


def from_masks(core: np.ndarray, m: np.ndarray, um_per_px: float, min_um2: float = 0.15) -> list[Obj]:
    """objects from the half-resolution masks (what stands out; the same grown): connected parts of the grown
    mask, each with its box, mask, size and whether it lies whole in the frame (labelling: on the CPU)"""
    from scipy import ndimage
    hh, ww = m.shape
    s2 = 2 * um_per_px
    lab, n = ndimage.label(m)
    if n == 0:
        return []
    out = []
    min_px = max(3, int(min_um2 / s2 ** 2))
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        part = lab[sl] == i
        c = core[sl] & part
        area = int(c.sum())
        if area < min_px:
            continue
        y0, y1 = sl[0].start, sl[0].stop
        x0, x1 = sl[1].start, sl[1].stop
        whole = x0 > 0 and y0 > 0 and x1 < ww and y1 < hh
        cy, cx = ndimage.center_of_mass(c)
        out.append(Obj((2 * x0, 2 * y0, 2 * x1, 2 * y1), part, bool(whole), 4 * area,
                       (2 * (x0 + cx) + 0.5, 2 * (y0 + cy) + 0.5)))
    return out


@dataclass
class Group:
    members: list = field(default_factory=list)     # (frame key, index in that frame's list)
    box: np.ndarray = None                           # stage um x0, y0, x1, y1
    owner: int | None = None


class Registry:
    def __init__(self, M, frame_wh):
        self.M = np.asarray(M, float)
        self.w, self.h = frame_wh
        self.per_frame: dict = {}                    # key -> [Obj]
        self.groups: list[Group] = []

    def add(self, key, objs):
        self.per_frame[key] = objs

    def _stage_box(self, o, x):
        c = np.array([(self.w - 1) / 2, (self.h - 1) / 2])
        x0, y0, x1, y1 = o.box
        P = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], float) - c
        S = P @ self.M.T + x
        return np.r_[S.min(0), S.max(0)]

    def resolve(self, poses: dict):
        """group the objects of all frames (poses: key -> centre um) and choose owners"""
        items = []
        for k, objs in self.per_frame.items():
            if k not in poses:
                continue
            for i, o in enumerate(objs):
                items.append((k, i, self._stage_box(o, poses[k])))
        n = len(items)
        parent = list(range(n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        if n:
            B = np.array([it[2] for it in items])
            order = np.argsort(B[:, 0])
            # sweep along x: boxes that overlap (and are of similar place) are one object
            for a_i in range(n):
                a = order[a_i]
                for b_i in range(a_i + 1, n):
                    b = order[b_i]
                    if B[b, 0] > B[a, 2]:
                        break
                    if items[a][0] == items[b][0]:
                        continue
                    ix = min(B[a, 2], B[b, 2]) - max(B[a, 0], B[b, 0])
                    iy = min(B[a, 3], B[b, 3]) - max(B[a, 1], B[b, 1])
                    if ix > 0 and iy > 0:
                        inter = ix * iy
                        sa = (B[a, 2] - B[a, 0]) * (B[a, 3] - B[a, 1])
                        sb = (B[b, 2] - B[b, 0]) * (B[b, 3] - B[b, 1])
                        if inter > 0.25 * min(sa, sb):
                            parent[find(a)] = find(b)
        gs: dict = {}
        for idx in range(n):
            gs.setdefault(find(idx), []).append(idx)
        self.groups = []
        for mem in gs.values():
            g = Group([(items[i][0], items[i][1]) for i in mem])
            bx = np.array([items[i][2] for i in mem])
            g.box = np.r_[bx[:, :2].min(0), bx[:, 2:].max(0)]
            best = None
            for i in mem:
                k, j, _ = items[i]
                o = self.per_frame[k][j]
                if not o.whole:
                    continue
                x0, y0, x1, y1 = o.box
                room = min(x0, y0, self.w - 1 - x1, self.h - 1 - y1)
                if best is None or room > best[0]:
                    best = (room, k, j)
            if best is not None:
                g.owner = (best[1], best[2])
            self.groups.append(g)
        return self.stats()

    def stats(self):
        whole = sum(g.owner is not None for g in self.groups)
        return {"objects": len(self.groups), "whole_from_one_frame": whole, "cut": len(self.groups) - whole,
                "seen_per_object_median": float(np.median([len(g.members) for g in self.groups])) if self.groups else 0}
