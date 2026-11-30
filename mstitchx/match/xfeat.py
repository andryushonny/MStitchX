"""XFeat + LighterGlue (verlab/accelerated_features, Apache-2.0), through torch.hub, on the GPU when there is one.

The network finds the match: keypoints and descriptors on both frames, matched by LighterGlue (or XFeat's own
semi-dense matcher where keypoints are few), every correspondence brought back to the frames' full-resolution
pixels. Under the stage's prior a one-point RANSAC on the translations keeps the consistent ones. The
measurement itself is then the same photometric refinement as the classical matcher's (`refine_lk`) on the full
overlap: a keypoint is located to ~0.3 px, the overlap as a whole to a few hundredths.

Needs `torch` and `kornia` (pip install mstitchx[neural]); the weights come down with torch.hub on first use, or
from a local clone (MSTITCHX_XFEAT=path/to/accelerated_features, its weights/ inside: no network needed)."""
from __future__ import annotations

import numpy as np

from .base import Match, Matcher, ncc_at, overlap_box, prepare, refine_lk


class XFeatLG(Matcher):
    name = "xfeat+lighterglue"

    def __init__(self, mode: str = "lighterglue", top_k: int = 4096, device: str | None = None, inlier_px: float = 1.5,
                 min_inliers: int = 12, min_ncc: float = 0.3, max_spread: float = 0.5, refine: bool = True,
                 repo: str | None = None):
        import os
        import sys
        import torch
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        repo = repo or os.environ.get("MSTITCHX_XFEAT")
        if repo:
            # a local clone of verlab/accelerated_features (weights/ inside it): no download at run time
            if repo not in sys.path:
                sys.path.insert(0, repo)
            from modules.xfeat import XFeat
            self.model = XFeat(weights=os.path.join(repo, "weights", "xfeat.pt"), top_k=top_k).eval()
        else:
            self.model = torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True, top_k=top_k).to(self.device).eval()
        self.mode, self.top_k = mode, top_k
        self.inlier_px, self.min_inliers = inlier_px, min_inliers
        self.min_ncc, self.max_spread, self.refine = min_ncc, max_spread, refine
        self.name = "xfeat*" if mode == "star" else "xfeat+lighterglue"

    def _tensor(self, img):
        g = np.asarray(img, np.float32)
        if g.ndim == 3:
            g = g.mean(axis=2)
        lo, hi = np.percentile(g, [0.5, 99.5])
        g = np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1)
        t = self.torch.from_numpy(np.repeat(g[None, None], 3, axis=1)).to(self.device)
        return t

    def correspondences(self, a, b):
        """(pa, pb): matched points in a and b (full-resolution px)"""
        torch = self.torch
        ta, tb = self._tensor(a), self._tensor(b)
        with torch.inference_mode():
            if self.mode == "star":
                r = self.model.match_xfeat_star(ta, tb, top_k=self.top_k)
                if isinstance(r, (list, tuple)) and len(r) == 2:
                    pa, pb = r
                else:                                   # batched form: [N x 4] (x1, y1, x2, y2) per pair
                    m = r[0] if isinstance(r, (list, tuple)) else r
                    m = m.detach().cpu().numpy() if hasattr(m, "detach") else np.asarray(m)
                    pa, pb = m[:, :2], m[:, 2:4]
            else:
                fa = self.model.detectAndCompute(ta, top_k=self.top_k)[0]
                fb = self.model.detectAndCompute(tb, top_k=self.top_k)[0]
                fa.update({"image_size": (a.shape[1], a.shape[0])})
                fb.update({"image_size": (b.shape[1], b.shape[0])})
                r = self.model.match_lighterglue(fa, fb)
                pa, pb = r[0], r[1]                     # (and the indices, in newer versions)
        to_np = lambda v: v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
        return to_np(pa).astype(float), to_np(pb).astype(float)

    def match(self, a, b, prior, radius) -> Match:
        prior = np.asarray(prior, float)
        pa, pb = self.correspondences(a, b)
        A, B = prepare(a), prepare(b)
        if len(pa) == 0:
            return Match(prior, np.eye(2) * 1e6, -1, False, method=self.name, why="no correspondences")
        t = pa - pb                                       # each match's own d
        near = np.hypot(*(t - prior).T) <= radius
        t = t[near]
        if len(t) < self.min_inliers:
            return Match(prior, np.eye(2) * 1e6, -1, False, method=self.name,
                         why=f"{len(t)} correspondences within the stage's reach", diag={"matches": int(len(pa))})
        # one-point RANSAC on translations: the largest group within inlier_px, then the second largest
        groups = []
        left = np.ones(len(t), bool)
        for _ in range(2):
            if left.sum() < 3:
                break
            cnt = [(np.hypot(*(t[left] - c).T) <= self.inlier_px).sum() for c in t[left]]
            c = t[left][int(np.argmax(cnt))]
            inl = left & (np.hypot(*(t - c).T) <= self.inlier_px)
            groups.append((int(inl.sum()), np.median(t[inl], axis=0)))
            left &= ~(np.hypot(*(t - c).T) <= 3 * self.inlier_px)
        n1, d1 = groups[0]
        if self.refine:
            # the features' translation is good to a pixel or two; the measurement is the full overlap's:
            # phase correlation within a few px of it, then the same Gauss-Newton refinement
            from .phasecorr import PhaseCorr
            pm = PhaseCorr(peaks=3).match_prepared(A, B, d1, max(4.0, 3 * self.inlier_px))
            d, cov = pm.d, pm.cov
        else:
            d, cov = d1, np.eye(2) * (0.3 ** 2) / max(n1, 1) * 4
        n, npx = ncc_at(A, B, d)
        alt = groups[1] if len(groups) > 1 else (0, None)
        alt_ncc = ncc_at(A, B, alt[1])[0] if alt[1] is not None else 0.0
        bx0, by0, bx1, by1 = overlap_box(A.shape, B.shape, d)
        qs = []
        if bx1 - bx0 >= 48 and by1 - by0 >= 48:
            mx, my = (bx0 + bx1) // 2, (by0 + by1) // 2
            for q in [(bx0, by0, mx, my), (mx, by0, bx1, my), (bx0, my, mx, by1), (mx, my, bx1, by1)]:
                dq, cq, _, uq = refine_lk(A, B, d, box=q, iters=10)
                if uq > 200 and np.trace(cq) < 1.0:
                    qs.append(dq)
        spread = float(np.max(np.hypot(*(np.array(qs) - d).T))) if len(qs) >= 2 else 0.0
        # honest uncertainty: the formal one (noise only) plus how far independent parts of the overlap
        # disagree (texture-poor overlaps, residual distortion), never below 0.01 px
        cov = cov + np.eye(2) * ((spread / 2) ** 2 + 0.01 ** 2)
        why = []
        if n < self.min_ncc:
            why.append(f"ncc {n:.2f}")
        if spread > self.max_spread:
            why.append(f"parts disagree by {spread:.2f} px")
        if alt[1] is not None and alt_ncc > 0.9 * n:
            why.append("another translation almost as good")
        return Match(np.asarray(d, float), cov, n, n >= self.min_ncc and spread <= self.max_spread, alt_ncc=alt_ncc,
                     alt_d=alt[1], spread_px=spread, n_px=npx, method=self.name, why="; ".join(why),
                     diag={"matches": int(len(pa)), "in_reach": int(len(t)), "inliers": n1,
                           "feature_d": np.round(d1, 3).tolist()})
