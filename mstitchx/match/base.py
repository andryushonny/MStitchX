from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Match:
    d: np.ndarray                    # b's origin in a's pixels (x, y)
    cov: np.ndarray                  # 2x2 px^2
    ncc: float                       # agreement of the overlap at d (high-passed)
    ok: bool                         # accepted by the matcher's own rules
    alt_ncc: float = 0.0             # the best other candidate (another place, > 2 px away)
    alt_d: np.ndarray | None = None
    spread_px: float = 0.0           # how far independent parts of the overlap disagree
    n_px: int = 0                    # pixels the measurement rests on
    method: str = ""
    why: str = ""                    # why not accepted, or what is doubtful
    diag: dict = field(default_factory=dict)

    @property
    def ambiguous(self) -> bool:
        return self.alt_d is not None and self.alt_ncc > 0.9 * self.ncc


def verdict(name, d, cov, n_ref, spread, alt_ncc, alt_d, npx, min_ncc, max_spread, diag=None, z_min=6.0) -> Match:
    """the same acceptance rules for every matcher. Honest uncertainty: the formal covariance (noise only) plus
    how far independent parts of the overlap disagree (texture-poor overlaps, residual distortion), never below
    0.01 px. Accepted when the four quarters of the overlap agree within max_spread and the match is real:
    either NCC over the whole overlap >= min_ncc, or - over faint substrate, where even the right match has a
    low NCC - it stands far above chance: two unrelated band-passed overlaps of n pixels correlate by about
    +-sqrt(4 / n) (measured: ~3 pixels per independent sample), so NCC >= z_min times that, and at least twice
    the best other candidate. A candidate elsewhere almost as good makes the pair doubtful (kept out until its
    neighbours settle it)."""
    cov = np.asarray(cov, float) + np.eye(2) * ((spread / 2) ** 2 + 0.01 ** 2)
    chance = float(np.sqrt(4.0 / max(npx, 1)))
    z = n_ref / chance
    strong = n_ref >= min_ncc
    # over faint substrate also: measured to half a pixel or better (Gauss-Newton wanders on noise)
    faint = (z >= z_min and n_ref >= 2.0 * max(alt_ncc, 0.0) and n_ref >= 0.02
             and float(np.sqrt(np.trace(cov))) <= 0.5)
    why = []
    if not (strong or faint):
        why.append(f"ncc {n_ref:.3f}: under {min_ncc} and only {z:.1f} sigma above chance")
    if spread > max_spread:
        why.append(f"parts disagree by {spread:.2f} px")
    if alt_d is not None and alt_ncc > 0.9 * n_ref:
        why.append(f"another match {np.round(np.asarray(alt_d) - d, 1).tolist()} px away almost as good ({alt_ncc:.2f})")
    diag = dict(diag or {})
    diag["ncc_sigma"] = round(float(z), 1)
    if faint and not strong:
        diag["faint"] = True
    return Match(np.asarray(d, float), cov, float(n_ref), bool((strong or faint) and spread <= max_spread),
                 alt_ncc=float(alt_ncc), alt_d=None if alt_d is None else np.asarray(alt_d, float),
                 spread_px=float(spread), n_px=int(npx), method=name, why="; ".join(why), diag=diag)


def not_fixed(cands, prior, near_px=2.0, far_px=6.0):
    """drop candidates at (almost) zero shift when the stage says the frames are well apart: what the optics put
    in every frame at the same pixel (dust, vignetting left over by the flat field) correlates there, and over
    faint substrate that peak can beat the true one"""
    prior = np.asarray(prior, float)
    if np.hypot(*prior) <= far_px:
        return cands
    return [c for c in cands if np.hypot(*np.asarray(c, float)) > near_px]


class Matcher:
    name = "base"

    def match(self, a: np.ndarray, b: np.ndarray, prior: np.ndarray, radius: float) -> Match:
        raise NotImplementedError


def _blur(img, sigma):
    if sigma <= 0:
        return img
    h, w = img.shape
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
    g = np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))
    return np.fft.irfft2(np.fft.rfft2(img) * g, s=img.shape)


def prepare(img: np.ndarray, hp_sigma: float = 8.0, lp_sigma: float = 0.7) -> np.ndarray:
    """grey, band-passed (the lighting and the pixel noise out), float64"""
    g = np.asarray(img, np.float64)
    if g.ndim == 3:
        g = g.mean(axis=2)
    return _blur(g, lp_sigma) - _blur(g, hp_sigma)


def sample(img, x, y):
    h, w = img.shape
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    ax, ay = x - x0, y - y0
    ok = (x0 >= 0) & (y0 >= 0) & (x0 < w - 1) & (y0 < h - 1)
    x0c, y0c = np.clip(x0, 0, w - 2), np.clip(y0, 0, h - 2)
    v = ((img[y0c, x0c] * (1 - ax) + img[y0c, x0c + 1] * ax) * (1 - ay)
         + (img[y0c + 1, x0c] * (1 - ax) + img[y0c + 1, x0c + 1] * ax) * ay)
    return v, ok


def overlap_box(shape_a, shape_b, d, inset=2):
    """b's pixels (x0, y0, x1, y1) whose u + d falls inside a"""
    ha, wa = shape_a
    hb, wb = shape_b
    x0 = max(0, int(np.ceil(-d[0])) + inset)
    y0 = max(0, int(np.ceil(-d[1])) + inset)
    x1 = min(wb, int(np.floor(wa - 1 - d[0])) - inset)
    y1 = min(hb, int(np.floor(ha - 1 - d[1])) - inset)
    return x0, y0, x1, y1


def ncc_at(A, B, d):
    x0, y0, x1, y1 = overlap_box(A.shape, B.shape, d)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return -1.0, 0
    v, u = np.mgrid[y0:y1, x0:x1]
    a, ok = sample(A, u + d[0], v + d[1])
    b = B[y0:y1, x0:x1]
    a, b = a[ok], b[ok]
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return (float((a * b).sum() / den) if den > 0 else -1.0), int(ok.sum())


def refine_lk(A, B, d, box=None, iters=30, tol=1e-4):
    """Translation by Gauss-Newton on the overlap, inverse-compositional: min sum (A(u + d) - B(u))^2 (both
    band-passed). The gradient and the 2x2 normal matrix are B's, computed once; each step samples A once.
    Returns (d, cov px^2, rms residual, pixels used)."""
    d = np.asarray(d, float).copy()
    x0, y0, x1, y1 = box if box is not None else overlap_box(A.shape, B.shape, d, inset=4)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return d, np.eye(2) * 1e6, np.inf, 0
    Bb = B[y0:y1, x0:x1]
    gy, gx = np.gradient(Bb)
    J = np.stack([gx.ravel(), gy.ravel()], 1)
    v, u = np.mgrid[y0:y1, x0:x1]
    u = u.ravel().astype(np.float64)
    v = v.ravel().astype(np.float64)
    bb = Bb.ravel()
    r = np.zeros(1)
    ok = np.zeros(len(u), bool)
    H = None
    for _ in range(iters):
        a, ok = sample(A, u + d[0], v + d[1])
        if ok.sum() < 64:
            return d, np.eye(2) * 1e6, np.inf, int(ok.sum())
        r = (a - bb)[ok]
        r = r - r.mean()            # brightness between the frames may differ a little
        Jk = J[ok]
        H = Jk.T @ Jk
        if np.linalg.cond(H) > 1e8:
            return d, np.eye(2) * 1e6, np.inf, int(ok.sum())
        step = np.linalg.solve(H, Jk.T @ r)
        d -= step
        if np.hypot(*step) < tol:
            break
    s2 = float((r * r).mean())
    # neighbouring residuals are correlated (the band-pass): the formal covariance times a factor
    cov = s2 * np.linalg.inv(H) * 9.0
    return d, cov, float(np.sqrt(s2)), int(ok.sum())
