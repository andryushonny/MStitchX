"""Lithography crosses: found in a frame by themselves, put on their lattice, used as the map's ruler.

Detector (the same as MStitch 0.9's, same author, MIT): two long thin lines of one shade through a point, each
of the four arms standing out of the background on its own (numbers, specks and crystals do not make four
straight arms), then the centre sub-pixel from the arms' profiles (~0.02-0.05 px).

Lattice (`Lattice`): every cross centre seen (stage um, by its frame's current pose) given its node on the
drawing: through MControl's stage -> drawing transform when the sample's lattice is known (its labels then are
the drawing's numbers), else through a lattice estimated from the crosses themselves (nearest-neighbour vectors:
pitch and angle; numbers relative). The graph then holds every sighting to its node: x_k + M (u - c) =
O + S D, D the node's place on the drawing, O and S (a turn and a scale, no shear: the e-beam's lattice is
square and true) fitted with the frames. One cross in five is held out: never in the fit, its distance from its
node is the map's accuracy, in um, measured on the sample itself.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear, NaN outside."""
    h, w = img.shape
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    ok = (x0 >= 0) & (y0 >= 0) & (x0 < w - 1) & (y0 < h - 1)
    x0c, y0c = np.clip(x0, 0, w - 2), np.clip(y0, 0, h - 2)
    v = (img[y0c, x0c] * (1 - fx) * (1 - fy) + img[y0c, x0c + 1] * fx * (1 - fy)
         + img[y0c + 1, x0c] * (1 - fx) * fy + img[y0c + 1, x0c + 1] * fx * fy)
    return np.where(ok, v, np.nan).astype(np.float32)


def blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian by FFT (edges reflected)."""
    h, w = img.shape
    p = int(3 * sigma) + 1
    a = np.pad(img, p, mode="reflect")
    H, W = a.shape
    fy, fx = np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None, :]
    g = np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))
    return np.fft.irfft2(np.fft.rfft2(a) * g, s=a.shape)[p:p + h, p:p + w].astype(np.float32)


def _rotate(img: np.ndarray, deg: float) -> np.ndarray:
    """img turned by deg about its centre (sampled; NaN outside)."""
    h, w = img.shape
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    # output pixel (x, y) shows input at R(deg) (x - c) + c
    sx = c * (xx - cx) - s * (yy - cy) + cx
    sy = s * (xx - cx) + c * (yy - cy) + cy
    return sample(img, sx, sy)


def _arm_means(d: np.ndarray, L: int, c0: int):
    """mean of d along the four arms (right, left, down, up) from each pixel, c0..L pixels out."""
    h, w = d.shape
    n = L - c0
    C = np.zeros((h, w + 1), np.float64)
    C[:, 1:] = np.cumsum(d, axis=1)
    R = np.full((h, w), np.nan)
    Lf = np.full((h, w), np.nan)
    xs = np.arange(w)
    ok = xs + L < w
    R[:, ok] = (C[:, xs[ok] + L + 1] - C[:, xs[ok] + c0]) / (n + 1)
    ok = xs - L >= 0
    Lf[:, ok] = (C[:, xs[ok] - c0 + 1] - C[:, xs[ok] - L]) / (n + 1)
    Cy = np.zeros((h + 1, w), np.float64)
    Cy[1:] = np.cumsum(d, axis=0)
    D = np.full((h, w), np.nan)
    U = np.full((h, w), np.nan)
    ys = np.arange(h)
    ok = ys + L < h
    D[ok] = (Cy[ys[ok] + L + 1] - Cy[ys[ok] + c0]) / (n + 1)
    ok = ys - L >= 0
    U[ok] = (Cy[ys[ok] - c0 + 1] - Cy[ys[ok] - L]) / (n + 1)
    return R, Lf, D, U


def _peak_1d(p: np.ndarray, sign: float):
    """sub-pixel position of the arm in a profile across it (centroid of the part above half the peak)."""
    q = sign * (p - np.median(p))
    k = int(np.argmax(q))
    if k == 0 or k == len(q) - 1 or q[k] <= 0:
        return None
    a = b = k
    while a > 0 and q[a - 1] > 0.5 * q[k]:
        a -= 1
    while b < len(q) - 1 and q[b + 1] > 0.5 * q[k]:
        b += 1
    w = q[a:b + 1]
    return float((w * np.arange(a, b + 1)).sum() / w.sum())


@dataclass
class Cross:
    u: float            # frame px (x right)
    v: float            # frame px (y down)
    angle: float        # deg: arms along the frame's axes turned by this
    sign: float         # +1 brighter than the background, -1 darker
    z: float            # how far the weakest arm stands out (its noise sigmas)


def find_crosses(g: np.ndarray, um_per_px: float, arm_um: float = 5.0, width_um: float = 0.2,
                 angles=np.arange(-4.0, 4.01, 1.0), z_min: float = 8.0, edge: int = 2) -> list[Cross]:
    """Crosses in grey frame g (px of um_per_px): four arms, each standing out on its own."""
    g = np.asarray(g, np.float32)
    wpx = max(1.0, width_um / um_per_px)
    d = blur(g, max(0.6, 0.35 * wpx)) - blur(g, max(3.0, 4 * wpx))
    L = int(0.8 * arm_um / um_per_px)
    c0 = int(max(2, 2 * wpx))
    if L < c0 + 4:
        return []
    best = None
    for ang in angles:
        dr = _rotate(d, float(ang)) if ang else d
        dr = np.nan_to_num(dr, nan=0.0)
        R, Lf, D, U = _arm_means(dr, L, c0)
        arms = np.stack([R, Lf, D, U])
        sig = 1.4826 * np.nanmedian(np.abs(arms - np.nanmedian(arms)))
        for sign in (1.0, -1.0):
            sc = np.nanmin(sign * arms, axis=0) / max(sig, 1e-9)
            sc = np.nan_to_num(sc, nan=-np.inf)
            if best is None:
                best = (sc.copy(), np.full(sc.shape, ang), np.full(sc.shape, sign))
            else:
                b = sc > best[0]
                best[0][b], best[1][b], best[2][b] = sc[b], ang, sign
    sc, angs, signs = best
    h, w = g.shape
    out = []
    # strongest first; one per arm's length round it
    cand = np.argwhere(sc >= z_min)
    order = np.argsort(-sc[cand[:, 0], cand[:, 1]])
    taken = []
    for k in order:
        y, x = cand[k]
        if any(abs(x - tx) < L and abs(y - ty) < L for tx, ty in taken):
            continue
        taken.append((x, y))
        # back to the frame: the score map is in the turned image; its pixel (x, y) is frame point R (p - c) + c
        ang = float(angs[y, x])
        t = np.radians(ang)
        cx, cy = (w - 1) / 2, (h - 1) / 2
        u = np.cos(t) * (x - cx) - np.sin(t) * (y - cy) + cx
        v = np.sin(t) * (x - cx) + np.cos(t) * (y - cy) + cy
        r = refine(d, u, v, ang, float(signs[y, x]), L, c0, wpx)
        if r is None:
            continue
        u, v = r
        if not (edge + L <= u <= w - 1 - edge - L and edge + L <= v <= h - 1 - edge - L):
            continue
        out.append(Cross(u, v, ang, float(signs[y, x]), float(sc[y, x])))
    return out


def refine(d: np.ndarray, u: float, v: float, ang: float, sign: float, L: int, c0: int, wpx: float):
    """Centre sub-pixel: profiles across the arms (the image sampled along the cross's own axes), each arm's
    position by the centroid of its peak; the two vertical arms give x, the two horizontal ones y. Repeated
    until it stays put."""
    t = np.radians(ang)
    ex, ey = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])   # cross axes in frame px
    r = int(max(4, 3 * wpx))
    along = np.r_[-np.arange(c0, L + 1)[::-1], np.arange(c0, L + 1)].astype(np.float32)
    across = np.arange(-r, r + 1, dtype=np.float32)
    c = np.array([u, v], float)
    for _ in range(4):
        # vertical arms: points c + a ey + s ex; profile over s (median over a)
        P = c[None, None, :] + along[:, None, None] * ey + across[None, :, None] * ex
        pv = sample(d, P[..., 0], P[..., 1])
        P = c[None, None, :] + along[:, None, None] * ex + across[None, :, None] * ey
        ph = sample(d, P[..., 0], P[..., 1])
        if np.isnan(pv).any() or np.isnan(ph).any():
            return None
        sx = _peak_1d(np.median(pv, axis=0), sign)
        sy = _peak_1d(np.median(ph, axis=0), sign)
        if sx is None or sy is None:
            return None
        step = (sx - r) * ex + (sy - r) * ey
        c = c + step
        if np.hypot(*step) < 0.005:
            break
    return float(c[0]), float(c[1])


def held_out(node) -> bool:
    """one cross in five, by its node (the same crosses on every solve and every rescan)"""
    i, j = int(node[0]), int(node[1])
    return (i * 2 + j * 3) % 5 == 0


class Lattice:
    """Which node of the drawing each cross is. design: MControl's drawing.json (origin, pitch, cross_offset,
    stage_to_drawing once the operator has signed 2 crosses). Without stage_to_drawing the crosses are not used
    as the ruler (online.py); the self-estimate below is left for tools that ask for it.

    nodes(P) -> per cross (node (i, j) or None, Dq): Dq is the node's design place turned into the stage's
    orientation (the graph fits P = O + S Dq, S a small turn and scale)."""

    def __init__(self, design: dict | None = None):
        d = design or {}
        self.design = d
        p = d.get("pitch")
        self.pitch = np.asarray(p if p is not None else [np.nan, np.nan], float).reshape(-1)
        if self.pitch.size == 1:
            self.pitch = np.repeat(self.pitch, 2)
        self.origin = np.asarray(d.get("origin", [0.0, 0.0]), float)
        self.offset = np.asarray(d.get("cross_offset", [0.0, 0.0]), float)
        A = d.get("stage_to_drawing")
        self.A = np.asarray(A, float) if A is not None else None
        self.Ainv = np.linalg.inv(self.A[:, :2]) if self.A is not None else None
        self.O0 = None                       # self-estimated: the first cross, basis e (2x2, columns)
        self.e = None
        self.numbering = "lattice" if self.A is not None else "provisional"
        self.reach_um = float(d.get("reach_um", 4.0))

    def _estimate(self, P):
        """pitch and angle from the crosses' nearest-neighbour vectors"""
        P = np.asarray(P, float)
        if len(P) < 2:
            return False
        D = P[:, None, :] - P[None, :, :]
        r = np.hypot(D[..., 0], D[..., 1])
        r[r < 1e-6] = np.inf
        nn = r.min(1)
        known = np.all(np.isfinite(self.pitch))
        p = float(np.nanmean(self.pitch)) if known else float(np.median(nn))
        if not np.isfinite(p) or p <= 0:
            return False
        # with the drawing's pitch, only pairs of crosses a pitch apart (within 2 %) say where the lattice is
        tol = 0.02 if known else 0.25
        v = D[(r > (1 - tol) * p) & (r < (1 + tol) * p)]
        if not len(v):
            return False
        t4 = np.arctan2(v[:, 1], v[:, 0]) * 4
        th = np.arctan2(np.sin(t4).mean(), np.cos(t4).mean()) / 4
        if self.O0 is None:
            self.O0 = P[0].copy()
        c, s = np.cos(th), np.sin(th)
        self.e = np.array([[c, -s], [s, c]]) * p
        return True

    def nodes(self, P):
        P = np.asarray(P, float).reshape(-1, 2)
        out = []
        if self.A is not None:
            Dap = P @ self.A[:, :2].T + self.A[:, 2]
            n = np.round((Dap - self.origin - self.offset) / self.pitch) + 1
            D = self.origin + (n - 1) * self.pitch + self.offset
            # near its node only (the arms are 5 um, the numbers about 10 um off): the operator's lattice is good
            # to a few um over the scan
            far = np.hypot(*(Dap - D).T) > min(0.25 * np.nanmin(self.pitch), self.reach_um)
            Dq = D @ self.Ainv.T
            for k in range(len(P)):
                out.append((None, None) if far[k] else ((int(n[k, 0]), int(n[k, 1])), Dq[k]))
            return out
        if self.e is None and not self._estimate(P):
            return [(None, None)] * len(P)
        ei = np.linalg.inv(self.e)
        n = np.round((P - self.O0) @ ei.T)
        Dg = n @ self.e.T
        far = np.hypot(*((P - self.O0) - Dg).T) > 0.25 * np.linalg.norm(self.e[:, 0])
        for k in range(len(P)):
            out.append((None, None) if far[k] else ((int(n[k, 0]), int(n[k, 1])), Dg[k]))
        return out

    def design_scale(self):
        """um of the stage per um of the drawing implied by Dq (1 when the pitch is the design's)"""
        if self.Ainv is not None:
            return float(np.sqrt(abs(np.linalg.det(self.Ainv))))
        return 1.0 if np.all(np.isfinite(self.pitch)) else None
