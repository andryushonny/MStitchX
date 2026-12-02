"""A map drawn again from its frames where the operator put them (MControl's editor): the poses MStitchX found,
each frame moved by its own offset in its own pixels, nothing measured again. A draft stays grey."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .canvas import TiledCanvas, colour_half


def frame_files(frames_dir: Path) -> dict:
    """frame id -> its .npy: rRRR_cCCC (id = row * 100000 + col) and the retakes (their x_id)"""
    out = {}
    for j in Path(frames_dir).glob("*.json"):
        npy = j.with_suffix(".npy")
        if not npy.exists():
            continue
        st = j.stem
        if st.startswith("retake"):
            try:
                xid = json.loads(j.read_text()).get("x_id")
            except Exception:
                xid = None
            if xid is not None:
                out[int(xid)] = npy
            continue
        if st.startswith("r") and "_c" in st:
            try:
                r, c = int(st[1:st.index("_c")]), int(st[st.index("_c") + 2:])
            except ValueError:
                continue
            out[r * 100_000 + c] = npy
    return out


def rerender(frames_dir, map_dir, edits=None) -> Path:
    frames_dir, map_dir = Path(frames_dir), Path(map_dir)
    poses = json.loads((map_dir / "mstitchx_poses.json").read_text())
    man = json.loads((map_dir / "manifest.json").read_text())
    if edits is None:
        ep = map_dir / "edits.json"
        edits = json.loads(ep.read_text()) if ep.exists() else {}
    off = {int(k): np.asarray(v, float) for k, v in (edits.get("offsets_px") or {}).items()}
    M = np.asarray(poses["M"], float)
    w, h = int(poses["w"]), int(poses["h"])
    files = frame_files(frames_dir)
    fl = map_dir / "flat.npy"
    flat = np.load(fl) if fl.exists() else None
    metas = {}

    def load(key):
        p = files[key]
        m = metas.get(key)
        if m is None:
            jp = p.with_suffix(".json")
            m = metas[key] = json.loads(jp.read_text()) if jp.exists() else {}
        c = colour_half(np.load(p), str(m.get("fmt", "")), m.get("bits"))
        if flat is not None and flat.shape[0] >= 2 * c.shape[0] and flat.shape[1] >= 2 * c.shape[1]:
            fh = flat[:2 * c.shape[0], :2 * c.shape[1]].reshape(c.shape[0], 2, c.shape[1], 2).mean((1, 3))
            c = c / np.maximum(fh / max(float(np.mean(fh)), 1e-9), 0.05)[..., None]
        return c

    um_per_px = float(np.sqrt(abs(np.linalg.det(M))))
    cv = TiledCanvas(M, (h, w), um_per_px, load=load)
    cv.grey = bool(man.get("grey"))
    for f in poses["frames"]:
        k = int(f["id"])
        if k not in files:
            continue
        x = np.asarray(f["x"], float) + (M @ off[k] if k in off else 0.0)
        cv.set_frame(k, None, x)
    # the old tiles out (a map of another extent leaves none behind)
    for t in (map_dir / "tiles").glob("*"):
        t.unlink()
    keep = {k: v for k, v in man.items() if k not in ("size", "origin", "stage_from_px", "tiles", "tile", "um_per_px", "drawing_from_px", "objects")}
    keep["edited"] = {"frames_moved": len(off)}
    cv.save(map_dir, extra=keep)
    # the overview MControl shows from afar, if the map had one
    ov = map_dir / "overview.png"
    if ov.exists():
        ov.unlink()
    return map_dir
