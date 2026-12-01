"""How true the panorama is.

Against the truth (simulator, or a calibration target whose geometry is known):
    position     each keyframe's centre against where it really was, after the one free translation (the
                 recording's frame of reference): median, p95, max, in px and um
    across seams for every accepted pair of different rows (and passes): the error of their relative
                 position - what a length measured across that seam gets wrong
    lengths      control points (crystal ends, crosses) seen in different frames: the error of the distance
    angles       and of the direction between them
Without truth (a real scan): the residuals of accepted pairs by kind, rejected and doubtful pairs, islands,
backlash, the frames flagged for a reshoot."""
from __future__ import annotations

import json

import numpy as np


def _q(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}


def acceptance(g: dict, flags) -> dict:
    """the gate: what must hold for the map to be used for lithography (thresholds preliminary)"""
    checks = []
    cr = g.get("crosses") or {}
    if cr.get("lattice"):
        h = cr.get("held_out_um") or {}
        if h:
            checks.append(("held-out crosses p95 <= 0.1 um", h.get("p95", 9) <= 0.1, h.get("p95")))
        s = cr.get("same_cross_in_frames_um") or {}
        if s:
            checks.append(("one cross in several frames: spread p95 <= 0.1 um", s.get("p95", 9) <= 0.1, s.get("p95")))
        checks.append(("no cross off its node", cr.get("misplaced", 1) == 0, cr.get("misplaced")))
        if cr.get("scale_ppm_vs_drawing") is not None:
            checks.append(("scale vs the drawing within 300 ppm", abs(cr["scale_ppm_vs_drawing"]) <= 300, cr["scale_ppm_vs_drawing"]))
    else:
        checks.append(("crosses on a lattice (the ruler)", False, "no lattice: sign 2 crosses on a map in MControl"))
    for k, c in (g.get("cycles") or {}).items():
        checks.append((f"{k} cycles: pairs as good as they say (sigma scale <= 2)", c["sigma_scale"] <= 2.0, c["sigma_scale"]))
    stage_only = sum("stage alone" in w for _, w in flags)
    checks.append(("no frame on the stage alone", stage_only == 0, stage_only))
    checks.append(("one piece (islands == 1)", g.get("islands", 9) == 1, g.get("islands")))
    return {"pass": all(c[1] for c in checks), "checks": [{"check": c[0], "ok": bool(c[1]), "value": c[2]} for c in checks]}


def build(stitcher, recording=None, world=None) -> dict:
    g = stitcher.graph
    s = stitcher.s
    rep = {"graph": g.stats, "matcher": getattr(stitcher.matcher, "name", "?"),
           "timing_s": {"prepare": round(getattr(stitcher, "t_prep", 0.0), 3), "match": round(stitcher.t_match, 3),
                        "solve": round(stitcher.t_solve, 3), "map": round(getattr(stitcher, "t_render", 0.0), 3),
                        "device": getattr(stitcher.matcher, "info", {}).get("device", "cpu")},
           "frames": len(g.nodes), "soft": len(stitcher.soft), "flags": len(stitcher.flags),
           "acceptance": acceptance(g.stats, stitcher.flags),
           "objects": stitcher.registry.stats() if getattr(stitcher, "registry", None) else None}
    by_kind = {}
    for e in g.edges:
        by_kind.setdefault(e.kind, {"ok": 0, "rejected": 0, "doubtful": 0, "resid_px": []})
        by_kind[e.kind][e.state if e.state in ("ok", "rejected", "doubtful") else "rejected"] += 1
        if e.state == "ok":
            by_kind[e.kind]["resid_px"].append(e.resid_px)
    rep["pairs"] = {k: {**{kk: vv for kk, vv in v.items() if kk != "resid_px"}, "resid_px": _q(v["resid_px"])}
                    for k, v in by_kind.items()}
    if recording is not None:
        truth = {f.id: np.asarray(f.meta["truth_um"]) for f in recording.frames if "truth_um" in f.meta}
        if truth:
            keys = [n.key for n in g.nodes if n.key in truth]
            X = np.array([g.nodes[g.index[k]].x for k in keys])
            T = np.array([truth[k] for k in keys])
            S = np.array([g.nodes[g.index[k]].s for k in keys])
            off = np.median(X - T, axis=0)
            err = np.hypot(*(X - T - off).T)
            st = np.hypot(*(S - T - np.median(S - T, axis=0)).T)
            # frames the pictures hold (at least one accepted pair), and those only the stage places
            held = np.zeros(len(g.nodes), bool)
            for e in g.edges:
                if e.state == "ok":
                    held[e.a] = held[e.b] = True
            hk = np.array([held[g.index[k]] for k in keys])
            rep["truth"] = {"position_um": _q(err), "position_px": _q(err / s), "stage_alone_um": _q(st),
                            "held_by_pictures_um": _q(err[hk]), "stage_only_um": _q(err[~hk]),
                            "stage_only_frames": int((~hk).sum())}
            seams = []
            for e in g.edges:
                if e.state != "ok" or e.kind == "row":
                    continue
                ka, kb = g.nodes[e.a].key, g.nodes[e.b].key
                if ka in truth and kb in truth:
                    seams.append(np.hypot(*((g.nodes[e.b].x - g.nodes[e.a].x) - (truth[kb] - truth[ka]))))
            rep["truth"]["across_seams_um"] = _q(seams)
            if world is not None and world.control:
                rep["truth"].update(_control(stitcher, truth, world))
    return rep


def _control(stitcher, truth, world):
    """lengths and angles between control points seen in different frames (one frame each: the one whose
    centre is nearest), as the panorama would measure them"""
    g = stitcher.graph
    half = np.abs(stitcher.M) @ np.array([stitcher.w, stitcher.h]) / 2 * 0.9
    seen = []
    # the sample's own control points, and a grid of points over the scanned area (with a translation-only
    # model a point's error is its frame's: any point measures the seams equally well)
    pts = list(world.control)
    T = np.array(list(truth.values()))
    lo, hi = T.min(axis=0), T.max(axis=0)
    for x in np.arange(lo[0], hi[0], 7.0):
        for y in np.arange(lo[1], hi[1], 7.0):
            pts.append(("grid", x, y))
    for name, x, y in pts:
        P = np.array([x, y])
        best = None
        for n in g.nodes:
            if n.key not in truth:
                continue
            d = np.abs(P - truth[n.key])
            if (d < half).all():
                r = np.hypot(*(d / half))
                if best is None or r < best[0]:
                    best = (r, n)
        if best:
            n = best[1]
            # where the panorama puts the point: through that frame's solved place
            seen.append((name, P, n.x + (P - truth[n.key]), n.row, n.pas))
    dl, da = [], []
    for i in range(len(seen)):
        for j in range(i + 1, len(seen)):
            a, b = seen[i], seen[j]
            if (a[3], a[4]) == (b[3], b[4]):
                continue                                  # same row: not across a row seam
            L_true = np.hypot(*(b[1] - a[1]))
            if L_true < 5 or L_true > 80:
                continue
            v_est = b[2] - a[2]
            v_true = b[1] - a[1]
            dl.append(abs(np.hypot(*v_est) - L_true))
            da.append(abs(np.degrees(np.arctan2(v_est[1], v_est[0]) - np.arctan2(v_true[1], v_true[0]))) % 360)
    da = [min(a, 360 - a) for a in da]
    return {"lengths_across_rows_um": _q(dl), "angles_across_rows_deg": _q(da), "control_points": len(seen)}


def text(rep) -> str:
    out = [f"matcher {rep['matcher']}: {rep['frames']} frames, {rep['soft']} soft, {rep['flags']} flagged; "
           f"graph {json.dumps(rep['graph'])}"]
    for k, v in rep.get("pairs", {}).items():
        r = v["resid_px"]
        out.append(f"  pairs {k}: ok {v['ok']}, rejected {v['rejected']}, doubtful {v['doubtful']}; residual median "
                   f"{r.get('median', float('nan')):.4f} px, p95 {r.get('p95', float('nan')):.4f}")
    a = rep.get("acceptance")
    if a:
        out.append("  acceptance: " + ("PASS" if a["pass"] else "NOT YET") + "; " +
                   "; ".join(f"{'ok' if c['ok'] else 'NO'} {c['check']} ({c['value']})" for c in a["checks"]))
    if rep.get("objects"):
        out.append(f"  objects: {json.dumps(rep['objects'])}")
    t = rep.get("truth")
    if t:
        f = lambda q, u: f"median {q['median']:.4f}, p95 {q['p95']:.4f}, max {q['max']:.4f} {u} (n {q['n']})" if q.get("n") else "-"
        out.append(f"  truth: frames held by the pictures {f(t['held_by_pictures_um'], 'um')}; placed by the stage only "
                   f"({t['stage_only_frames']}) {f(t['stage_only_um'], 'um')}; the stage alone everywhere {f(t['stage_alone_um'], 'um')}")
        out.append(f"  across row seams: {f(t['across_seams_um'], 'um')}")
        if "lengths_across_rows_um" in t:
            out.append(f"  lengths across rows: {f(t['lengths_across_rows_um'], 'um')}; angles: {f(t['angles_across_rows_deg'], 'deg')}")
    return "\n".join(out)


def manifest_extra(stitcher) -> dict:
    """what MControl reads from a map's manifest: the quality block (MStitch's names, so the card shows it) and,
    when the sample's lattice is known, where the map's pixels are on the drawing"""
    g = stitcher.graph
    cr = g.stats.get("crosses") or {}
    out = {"acceptance": acceptance(g.stats, stitcher.flags)}
    if cr.get("lattice"):
        h = cr.get("held_out_um") or {}
        out["quality"] = {"bundle_loo_median_um": h.get("median"), "bundle_loo_max_um": h.get("max"),
                          "bundle_crosses": cr.get("nodes"), "bundle_numbering": stitcher.lattice.numbering,
                          "crosses": cr}
        L = stitcher.lattice
        if L.A is not None and stitcher.canvas is not None and stitcher.canvas.origin is not None:
            # stage P = O + S Ainv D  ->  D = (S Ainv)^-1 (P - O); map pixel k -> stage (MStitch convention)
            O, ax, ay = g.lat[:2], g.lat[2], g.lat[3]
            T = np.linalg.inv(np.array([[ax, -ay], [ay, ax]]) @ L.Ainv)
            out["stage_to_drawing_fitted"] = np.c_[T, -T @ O].tolist()
    return out
