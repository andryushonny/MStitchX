"""MStitchX against MStitch on the same frames, against the truth (a simulated recording).

    mstitchx to-mcontrol REC SCAN        a recording written as a MControl scan folder (r000_c000.npy + .json,
                                         profile.json): what MStitch stitches
    mstitchx compare REC --mstitch MAP --mstitchx RUN   positions against the truth, one table

For each method: where every frame's centre ended up against where it really was (one common translation taken
out: the map's frame of reference is free), and every pair of nearby frames' distance and direction against
the truth (what a length or an angle measured across their seam gets wrong)."""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np

from .record import Recording


def to_mcontrol(rec_dir, out):
    rec = Recording.open(rec_dir)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cam = rec.session["camera"]
    m = np.linalg.inv(np.asarray(cam["matrix"], float))
    (out / "profile.json").write_text(json.dumps({"objective": "sim", "m": m.ravel().tolist(), "frame": [cam["w"], cam["h"]],
                                                  "repeatability_um": rec.session.get("stage", {}).get("reported_sigma_um", 1.5)}))
    lead = -min(f.meta.get("col", 0) for f in rec.frames)
    names = {}
    for f in rec.frames:
        j = f.meta.get("pass", 0) * 1000 + f.meta.get("row", 0)
        i = f.meta.get("col", 0) + lead
        stem = f"r{j:03d}_c{i:03d}"
        px = np.load(f.path)
        meta = dict(f.meta, w=int(px.shape[1]), h=int(px.shape[0]), bits=int(cam.get("bits", 12)),
                    fmt="mono16" if px.dtype != np.uint8 else "mono8")
        (out / f"{stem}.json").write_text(json.dumps(meta))
        shutil.copy(f.path, out / f"{stem}.npy")
        names[stem] = f.id
    (out / "ids.json").write_text(json.dumps(names))
    return out


def _mstitch_positions(scan, mapdir):
    """MStitch's poses.csv: index k = the k-th frame json in name order"""
    ids = json.loads((Path(scan) / "ids.json").read_text())
    stems = sorted(p.stem for p in Path(scan).glob("r*_c*.json"))
    out = {}
    with open(Path(mapdir) / "poses.csv") as f:
        for r in csv.DictReader(f):
            k = int(r["index"])
            out[ids[stems[k]]] = np.array([float(r["x_um"]) + float(r["dx_um"]), float(r["y_um"]) + float(r["dy_um"])])
            if r.get("reshoot") not in (None, "", "None"):
                out[ids[stems[k]]] = (out[ids[stems[k]]], "reshoot")
    return out


def _mstitchx_positions(run):
    p = json.loads((Path(run) / "poses.json").read_text())
    return {f["id"]: np.array(f["x"]) for f in p["frames"]}


def score(pos: dict, rec, fov_um, flagged=()):
    truth = {f.id: np.asarray(f.meta["truth_um"], float) for f in rec.frames if "truth_um" in f.meta}
    ids = [k for k in pos if k in truth]
    X = np.array([pos[k] for k in ids])
    T = np.array([truth[k] for k in ids])
    off = np.median(X - T, axis=0)
    e = np.hypot(*(X - T - off).T)
    q = lambda v: {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(np.max(v))}
    # nearby pairs: distance and direction errors
    dl, da = [], []
    for a in range(len(ids)):
        d = X[a + 1:] - X[a]
        t = T[a + 1:] - T[a]
        near = np.hypot(*t.T) < 1.5 * max(fov_um)
        if near.any():
            L, Lt = np.hypot(*d[near].T), np.hypot(*t[near].T)
            dl += list(np.abs(L - Lt))
            ang = np.degrees(np.abs(np.arctan2(d[near, 1], d[near, 0]) - np.arctan2(t[near, 1], t[near, 0])))
            da += list(np.minimum(ang, 360 - ang)[Lt > 0.3 * max(fov_um)])
    return {"frames": len(ids), "flagged": len(flagged), "position_um": q(e), "lengths_um": q(dl), "angles_deg": q(da)}


def compare(rec_dir, mstitch_scan=None, mstitch_map=None, mstitchx_runs=()):
    rec = Recording.open(rec_dir)
    cam = rec.session["camera"]
    fov = (cam["w"] * cam["um_per_px"], cam["h"] * cam["um_per_px"])
    rows = {}
    stage = {f.id: np.asarray(f.meta["xyz_um"][:2], float) for f in rec.frames}
    rows["stage alone"] = score(stage, rec, fov)
    if mstitch_map:
        raw = _mstitch_positions(mstitch_scan, mstitch_map)
        flagged = [k for k, v in raw.items() if isinstance(v, tuple)]
        pos = {k: (v[0] if isinstance(v, tuple) else v) for k, v in raw.items()}
        rows["MStitch"] = score(pos, rec, fov, flagged)
    for name, run in mstitchx_runs:
        rows[name] = score(_mstitchx_positions(run), rec, fov)
    return rows


def table(rows) -> str:
    head = "| method | frames | flagged | position median / p95 / max, um | lengths median / p95 / max, um | angles p95 / max, deg |"
    out = [head, "|" + "---|" * 6]
    for k, r in rows.items():
        p, l, a = r["position_um"], r["lengths_um"], r["angles_deg"]
        out.append(f"| {k} | {r['frames']} | {r['flagged']} | {p['median']:.4f} / {p['p95']:.4f} / {p['max']:.4f} | "
                   f"{l['median']:.4f} / {l['p95']:.4f} / {l['max']:.4f} | {a['p95']:.3f} / {a['max']:.3f} |")
    return "\n".join(out)
