"""Repeatability: the same place scanned twice, the two maps compared on the sample's own marks.

    mstitchx repeat RUN_A RUN_B

The crosses (by their lattice numbers when both maps know them; else nearest to nearest) and the objects
(centres) of map B put on map A's by the best turn + shift (no scale: nothing may be stretched); what is left
is how far the two scans disagree, place by place: median, p95, max in um, and the largest scale and turn
between them (from the fit with a scale, reported only)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _poses(run):
    run = Path(run)
    p = run / "mstitchx_poses.json"
    if not p.exists():
        p = run / "poses.json"
    return json.loads(p.read_text())


def _rigid(A, B):
    """R, t with A ~ R B + t (least squares, no scale)"""
    ca, cb = A.mean(0), B.mean(0)
    H = (B - cb).T @ (A - ca)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R, ca - R @ cb


def _pairs(PA, PB, R, t, tol):
    """nearest neighbours of B (moved) in A, mutual, within tol"""
    if not len(PA) or not len(PB):
        return []
    Bm = PB @ R.T + t
    D = np.hypot(Bm[:, None, 0] - PA[None, :, 0], Bm[:, None, 1] - PA[None, :, 1])
    ia = D.argmin(1)
    ib = D.argmin(0)
    return [(int(ia[j]), j) for j in range(len(PB)) if ib[ia[j]] == j and D[j, ia[j]] < tol]


def compare(run_a, run_b) -> dict:
    a, b = _poses(run_a), _poses(run_b)
    pts_a, pts_b, kinds = [], [], []
    if a.get("numbering") == "lattice" and b.get("numbering") == "lattice":
        na = {tuple(c["node"]): c["um"] for c in a.get("crosses", [])}
        for c in b.get("crosses", []):
            if tuple(c["node"]) in na:
                pts_a.append(na[tuple(c["node"])])
                pts_b.append(c["um"])
                kinds.append("cross")
    oa = np.array([o["centre_um"] for o in a.get("objects", []) if o.get("whole")] or np.zeros((0, 2)))
    ob = np.array([o["centre_um"] for o in b.get("objects", []) if o.get("whole")] or np.zeros((0, 2)))
    ca = np.array([c["um"] for c in a.get("crosses", [])] or np.zeros((0, 2)))
    cb = np.array([c["um"] for c in b.get("crosses", [])] or np.zeros((0, 2)))
    # the first alignment: crosses by number if there are, else the median shift of nearest objects
    if len(pts_a) >= 2:
        R, t = _rigid(np.array(pts_a), np.array(pts_b))
    else:
        R, t = np.eye(2), np.zeros(2)
        if len(oa) and len(ob):
            D = ob[:, None, :] - oa[None, :, :]
            near = np.hypot(D[..., 0], D[..., 1]).argmin(1)
            t = -np.median(ob - oa[near], 0)
    for tol in (5.0, 2.0, 1.0, 1.0):
        pa, pb, kinds = list(pts_a) if len(pts_a) >= 2 else [], list(pts_b) if len(pts_b) >= 2 else [], []
        kinds = ["cross"] * len(pa)
        if not pa:
            for i, j in _pairs(ca, cb, R, t, tol):
                pa.append(ca[i]); pb.append(cb[j]); kinds.append("cross")
        for i, j in _pairs(oa, ob, R, t, tol):
            pa.append(oa[i]); pb.append(ob[j]); kinds.append("object")
        if len(pa) < 2:
            return {"matched": len(pa), "why": "too few common marks"}
        R, t = _rigid(np.array(pa), np.array(pb))
    PA, PB = np.array(pa), np.array(pb)
    r = np.hypot(*(PA - (PB @ R.T + t)).T)
    q = lambda v: {"median": round(float(np.median(v)), 4), "p95": round(float(np.percentile(v, 95)), 4),
                   "max": round(float(np.max(v)), 4), "n": int(len(v))} if len(v) else None
    ks = np.array(kinds)
    # with a scale too (reported: a scan stretched against the other shows here)
    X = np.c_[PB, np.ones(len(PB))]
    Ax, *_ = np.linalg.lstsq(X, PA, rcond=None)
    sv = np.linalg.svd(Ax[:2].T, compute_uv=False)
    return {"matched": int(len(PA)), "residual_um": q(r), "crosses_um": q(r[ks == "cross"]), "objects_um": q(r[ks == "object"]),
            "turn_deg": round(float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), 4), "shift_um": np.round(t, 3).tolist(),
            "scale_ppm": [round(float((v - 1) * 1e6), 1) for v in sv]}
