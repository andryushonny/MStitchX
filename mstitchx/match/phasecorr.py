"""Phase correlation, done carefully (the classical baseline, after MIST and ASHLAR):

1. the overlap the stage predicts, cut from both frames (same size), band-passed, Hann-windowed;
2. the cross-power spectrum, partly whitened (|R|^0.7: fully whitened, a faint sample's pixel noise wins);
3. the strongest peaks within the stage's uncertainty, each checked by NCC over the whole true overlap at that
   shift (a peak's height alone is not evidence: a wrapped or periodic peak can be as high);
4. the best refined to a fraction of a pixel by Gauss-Newton on the full overlap (`refine_lk`), its covariance
   from the residual;
5. the same refinement on four independent quarters of the overlap: if they disagree, the pair is doubtful
   (a moving object, a wrong match held by one detail, distortion);
6. the best other candidate (> 2 px away) kept: a periodic structure shows as an alternative almost as good.
"""
from __future__ import annotations

import numpy as np

from .base import Match, Matcher, ncc_at, overlap_box, prepare, refine_lk


class PhaseCorr(Matcher):
    name = "phasecorr"

    def __init__(self, peaks: int = 6, power: float = 0.7, min_ncc: float = 0.3, max_spread: float = 0.5,
                 hp_sigma: float = 8.0):
        self.peaks, self.power, self.min_ncc, self.max_spread, self.hp = peaks, power, min_ncc, max_spread, hp_sigma

    def match(self, a, b, prior, radius) -> Match:
        A, B = prepare(a, self.hp), prepare(b, self.hp)
        return self.match_prepared(A, B, prior, radius)

    def match_prepared(self, A, B, prior, radius) -> Match:
        prior = np.asarray(prior, float)
        d0 = np.round(prior)
        x0, y0, x1, y1 = overlap_box(A.shape, B.shape, d0, inset=0)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return Match(prior, np.eye(2) * 1e6, -1, False, method=self.name, why="no overlap")
        bb = B[y0:y1, x0:x1]
        aa = A[int(y0 + d0[1]):int(y1 + d0[1]), int(x0 + d0[0]):int(x1 + d0[0])]
        h, w = bb.shape
        win = np.outer(np.hanning(h), np.hanning(w))
        Fa, Fb = np.fft.fft2(aa * win), np.fft.fft2(bb * win)
        R = Fa * np.conj(Fb)
        R /= np.abs(R) ** self.power + 1e-12
        c = np.fft.ifft2(R).real
        # shifts within the stage's reach only: a(u + d0 + r) = b(u) peaks at r
        ry, rx = np.fft.fftfreq(h) * h, np.fft.fftfreq(w) * w
        reach = (np.abs(ry)[:, None] <= radius) & (np.abs(rx)[None, :] <= radius)
        cc = np.where(reach, c, -np.inf)
        cands = []
        for _ in range(self.peaks):
            k = int(np.argmax(cc))
            iy, ix = np.unravel_index(k, cc.shape)
            if not np.isfinite(cc[iy, ix]):
                break
            cands.append(np.array([rx[ix], ry[iy]]))
            # suppress round it
            yy = (np.arange(h)[:, None] - iy + h // 2) % h - h // 2
            xx = (np.arange(w)[None, :] - ix + w // 2) % w - w // 2
            cc[(np.abs(yy) <= 2) & (np.abs(xx) <= 2)] = -np.inf
        if not cands:
            return Match(prior, np.eye(2) * 1e6, -1, False, method=self.name, why="no peak")
        scored = []
        for r in cands:
            d = d0 + r
            n, npx = ncc_at(A, B, d)
            scored.append((n, d, npx))
        scored.sort(key=lambda s: -s[0])
        n1, d1, npx = scored[0]
        alt = next(((n, d) for n, d, _ in scored[1:] if np.hypot(*(d - d1)) > 2.0), (0.0, None))
        d, cov, rms, used = refine_lk(A, B, d1)
        if np.hypot(*(d - d1)) > 1.5:          # the refinement ran off: keep the integer peak, doubtful
            d, cov = d1.astype(float), np.eye(2) * 0.25
        n_ref, _ = ncc_at(A, B, d)
        # four independent quarters of the overlap
        bx0, by0, bx1, by1 = overlap_box(A.shape, B.shape, d)
        qs = []
        if bx1 - bx0 >= 48 and by1 - by0 >= 48:
            mx, my = (bx0 + bx1) // 2, (by0 + by1) // 2
            for q in [(bx0, by0, mx, my), (mx, by0, bx1, my), (bx0, my, mx, by1), (mx, my, bx1, by1)]:
                dq, cq, _, uq = refine_lk(A, B, d, box=q, iters=10)
                if uq > 200 and np.all(np.isfinite(dq)) and np.trace(cq) < 1.0:
                    qs.append(dq)
        spread = float(np.max(np.hypot(*(np.array(qs) - d).T))) if len(qs) >= 2 else 0.0
        # honest uncertainty: the formal one (noise only) plus how far independent parts of the overlap
        # disagree (texture-poor overlaps, residual distortion), never below 0.01 px
        cov = cov + np.eye(2) * ((spread / 2) ** 2 + 0.01 ** 2)
        why = []
        ok = n_ref >= self.min_ncc
        if not ok:
            why.append(f"ncc {n_ref:.2f} < {self.min_ncc}")
        if spread > self.max_spread:
            why.append(f"parts disagree by {spread:.2f} px")
        if alt[1] is not None and alt[0] > 0.9 * n_ref:
            why.append(f"another match {np.round(alt[1] - d, 1).tolist()} px away almost as good ({alt[0]:.2f})")
        return Match(d, cov, n_ref, ok and spread <= self.max_spread, alt_ncc=float(alt[0]), alt_d=alt[1],
                     spread_px=spread, n_px=npx, method=self.name, why="; ".join(why),
                     diag={"peaks": [[float(s[0]), *np.round(s[1], 2).tolist()] for s in scored], "rms": rms})
