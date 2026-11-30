"""Pair matchers behind one interface: `match(a, b, prior_px, radius_px) -> Match`.

b(u) = a(u + d): frame b's pixel u shows what frame a shows at u + d; d is b's origin in a's pixels. Every
matcher returns d with its covariance, how sure it is, and what else looked nearly as good (the period of a
repeated structure); all of them end in the same photometric refinement on the full-resolution overlap, so they
differ in how they find the match, not in how precisely they measure it."""
from .base import Match, Matcher, refine_lk, prepare
from .phasecorr import PhaseCorr

__all__ = ["Match", "Matcher", "PhaseCorr", "refine_lk", "prepare", "get"]


def get(name: str, **kw) -> Matcher:
    name = name.lower()
    if name in ("pc", "phasecorr", "phase"):
        return PhaseCorr(**kw)
    if name in ("xfeat", "xfeat-lg", "xfeat+lighterglue"):
        from .xfeat import XFeatLG
        return XFeatLG(**kw)
    if name in ("xfeat*", "xfeat-star", "semidense"):
        from .xfeat import XFeatLG
        return XFeatLG(mode="star", **kw)
    raise ValueError(f"unknown matcher {name!r} (pc, xfeat, xfeat*)")
