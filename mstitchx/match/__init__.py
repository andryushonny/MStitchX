"""Pair matchers behind one interface: `match(a, b, prior_px, radius_px) -> Match` (CPU), or, on the card,
`add_frame(key, img)` + `match_many(jobs)` (all pairs of a new frame at once: `mstitchx.gpu.engine`).

b(u) = a(u + d): frame b's pixel u shows what frame a shows at u + d; d is b's origin in a's pixels. Every
matcher returns d with its covariance, how sure it is, and what else looked nearly as good (the period of a
repeated structure); all of them end in the same photometric refinement on the full-resolution overlap, so they
differ in how they find the match, not in how precisely they measure it.

    pc        phase correlation on the CPU (numpy): the classical baseline, no torch needed
    pc-gpu    the same, batched on the card
    neural    XFeat + LighterGlue find every pair (one batch per frame), the batched refinement measures it,
              keypoint tracks through time (x, y, t) go to the graph as landmarks: on the card (CUDA), or on the
              CPU through the same code when there is no card
    neural-mnn  XFeat's own mutual-nearest-neighbour matching instead of LighterGlue (no kornia needed)
"""
from .base import Match, Matcher, prepare, refine_lk, verdict
from .phasecorr import PhaseCorr

__all__ = ["Match", "Matcher", "PhaseCorr", "refine_lk", "prepare", "verdict", "get", "NAMES"]

NAMES = ["neural", "neural-mnn", "pc-gpu", "pc"]


def get(name: str, **kw):
    name = name.lower()
    if name in ("pc", "phasecorr", "phase"):
        return PhaseCorr(**kw)
    from ..gpu.engine import GpuMatcher
    if name in ("pc-gpu", "gpu"):
        return GpuMatcher(neural=False, **kw)
    if name in ("neural", "xfeat", "xfeat-lg", "xfeat+lighterglue", "xfeat*"):
        return GpuMatcher(neural=True, mode="lighterglue", **kw)
    if name in ("neural-mnn", "xfeat-mnn"):
        return GpuMatcher(neural=True, mode="mnn", **kw)
    raise ValueError(f"unknown matcher {name!r} ({', '.join(NAMES)})")
