"""The scan as a volume (x, y, t): the 2D surface with time as the third axis.

Every frame is placed where the graph put it (sub-pixel, from the original pixels) and flows in over its
neighbours at the moment it was taken: V[t] is the region as it looked after frame t. From the volume:

    xyt.npy       V[t, y, x] uint8 (memory-mapped: open with numpy, napari, Fiji); t in frame order
    times.json    each t's frame id and time (s from the first frame)
    xt.png, yt.png  cuts through the volume along the middle row / column of the region: how each place was
                  covered over time (a kymograph); a seam that is wrong shows as a step where a new frame arrives
    scatter.png   per pixel, how much the frames that saw it disagree after registration (standard deviation of
                  their values, all frames, not only the latest): noise where the registration is right; edges
                  light up where it is not, or where something on the sample changed (dust that moved)
    scatter.json  its numbers: median over the region and over the sharpest 5 % (edges)
    xyt.mp4 / xyt.gif   the volume played (ffmpeg if it is installed, else a small GIF)

    mstitchx slice REC RUN --region x0 y0 x1 y1 [--umpp 0.2] [--every 1] --out DIR
(RUN: the folder of `mstitchx run`, with poses.json; region in stage um.)"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .match.base import sample
from .record import Recording


def save_poses(stitcher, path):
    g = stitcher.graph
    # the crosses (one place per node: the mean of its sightings) and the objects (centre, size, owner frame):
    # what `mstitchx repeat` compares between two scans of the same place
    crosses = {}
    c0 = np.array([(stitcher.w - 1) / 2, (stitcher.h - 1) / 2])
    for k, u, D, held, node in g.cross:
        crosses.setdefault(tuple(node), []).append(g.nodes[k].x + g.M @ (np.asarray(u) - c0))
    objs = []
    reg = getattr(stitcher, "registry", None)
    if reg is not None:
        for grp in reg.groups:
            b = grp.box
            cen = [float((b[0] + b[2]) / 2), float((b[1] + b[3]) / 2)]
            if grp.owner is not None and grp.owner[0] in g.index:
                o = reg.per_frame[grp.owner[0]][grp.owner[1]]
                cen = (g.nodes[g.index[grp.owner[0]]].x + g.M @ (np.asarray(o.centre) - c0)).tolist()
            objs.append({"centre_um": cen,
                         "size_um": [float(b[2] - b[0]), float(b[3] - b[1])], "whole": grp.owner is not None,
                         "owner": None if grp.owner is None else int(grp.owner[0]), "seen": len(grp.members)})
    out = {"M": g.M.tolist(), "w": stitcher.w, "h": stitcher.h, "backlash_um": g.B.T.tolist(),
           "flat": None, "lattice": g.lat.tolist() if g.lat_on else None,
           "numbering": getattr(getattr(stitcher, "lattice", None), "numbering", None),
           "crosses": [{"node": list(n), "um": np.mean(v, 0).tolist(), "seen": len(v)} for n, v in crosses.items()],
           "objects": objs,
           "frames": [{"id": n.key, "x": n.x.tolist(), "s": n.s.tolist(), "t": n.t, "row": n.row, "pass": n.pas,
                       "approach": list(n.approach)} for n in g.nodes]}
    Path(path).write_text(json.dumps(out))
    if stitcher.flat is not None:
        np.save(Path(path).with_name("flat.npy"), stitcher.flat)


def build(rec_dir, run_dir, region, umpp=None, every=1, out=None, video=True):
    rec = Recording.open(rec_dir)
    pp = Path(run_dir) / "poses.json"
    if not pp.exists():
        pp = Path(run_dir) / "mstitchx_poses.json"          # a map written for MControl
    poses = json.loads(pp.read_text())
    fl = pp.with_name("flat.npy")
    flat = np.load(fl) if fl.exists() else None
    M = np.asarray(poses["M"], float)
    Minv = np.linalg.inv(M)
    w, h = poses["w"], poses["h"]
    s = umpp or float(np.sqrt(abs(np.linalg.det(M))))
    x0, y0, x1, y1 = region
    W, H = int(np.ceil((x1 - x0) / s)), int(np.ceil((y1 - y0) / s))
    X = x0 + (np.arange(W) + 0.5) * s
    Y = y1 - (np.arange(H) + 0.5) * s                       # image rows go down, stage y up
    XX, YY = np.meshgrid(X, Y)
    by_id = {f.id: f for f in rec.frames}
    half = np.abs(M) @ np.array([(w - 1) / 2, (h - 1) / 2])
    seq = [p for p in sorted(poses["frames"], key=lambda p: p["t"])
           if p["x"][0] + half[0] >= x0 and p["x"][0] - half[0] <= x1 and p["x"][1] + half[1] >= y0
           and p["x"][1] - half[1] <= y1 and p["id"] in by_id][::max(1, every)]
    if not seq:
        raise SystemExit("no frame reaches the region")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    V = np.lib.format.open_memmap(out / "xyt.npy", mode="w+", dtype=np.uint8, shape=(len(seq), H, W))
    cur = np.zeros((H, W), np.float32)
    n = np.zeros((H, W), np.float64)
    mean = np.zeros((H, W), np.float64)
    m2 = np.zeros((H, W), np.float64)
    lut = None
    times = []
    for t, p in enumerate(seq):
        img = by_id[p["id"]].image(keep=False).astype(np.float32)
        if flat is not None and flat.shape == img.shape:
            img = img / np.maximum(flat, 0.05)
        if lut is None:
            lut = np.percentile(img, [0.5, 99.8])
        xk = np.asarray(p["x"], float)
        du = Minv[0, 0] * (XX - xk[0]) + Minv[0, 1] * (YY - xk[1])
        dv = Minv[1, 0] * (XX - xk[0]) + Minv[1, 1] * (YY - xk[1])
        u, v = du + (w - 1) / 2, dv + (h - 1) / 2
        inside = (u >= 0) & (v >= 0) & (u < w - 1) & (v < h - 1)
        if inside.any():
            val, _ = sample(img, u[inside], v[inside])
            cur[inside] = val
            # Welford: the scatter of all frames that saw a pixel
            n[inside] += 1
            dlt = val - mean[inside]
            mean[inside] += dlt / n[inside]
            m2[inside] += dlt * (val - mean[inside])
        V[t] = np.clip((cur - lut[0]) / max(lut[1] - lut[0], 1e-9) * 255, 0, 255).astype(np.uint8)
        times.append({"t": t, "id": p["id"], "time_s": round(p["t"], 4)})
    V.flush()
    (out / "times.json").write_text(json.dumps(times))
    from PIL import Image
    Image.fromarray(np.ascontiguousarray(V[:, H // 2, :])).save(out / "xt.png")
    Image.fromarray(np.ascontiguousarray(V[:, :, W // 2].T)).save(out / "yt.png")
    sd = np.sqrt(m2 / np.maximum(n - 1, 1))
    sd[n < 2] = np.nan
    rng = lut[1] - lut[0]
    sdn = sd / max(rng, 1e-9)
    grad = np.hypot(*np.gradient(mean))
    seen = np.isfinite(sdn)
    edge = seen & (grad >= np.nanpercentile(np.where(seen, grad, np.nan), 95)) if seen.any() else seen
    rep = {"frames": len(seq), "size_px": [W, H], "um_per_px": s,
           "scatter_median": float(np.nanmedian(sdn)) if seen.any() else None,
           "scatter_edges_median": float(np.nanmedian(sdn[edge])) if edge.any() else None,
           "frames_per_pixel_median": float(np.median(n[n > 0])) if (n > 0).any() else 0,
           "note": "scatter in units of the display range; edges = sharpest 5 % of the region"}
    (out / "scatter.json").write_text(json.dumps(rep, indent=1))
    Image.fromarray(np.clip(np.nan_to_num(sdn) * 4 * 255, 0, 255).astype(np.uint8)).save(out / "scatter.png")
    if video:
        _video(V, out)
    return rep


def _video(V, out, fps=12):
    T, H, W = V.shape
    if shutil.which("ffmpeg"):
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}",
                              "-r", str(fps), "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                              "-preset", "veryfast", "-pix_fmt", "yuv420p", str(out / "xyt.mp4")], stdin=subprocess.PIPE)
        for t in range(T):
            p.stdin.write(np.ascontiguousarray(V[t]).tobytes())
        p.stdin.close()
        p.wait()
        return
    from PIL import Image
    k = max(1, int(np.ceil(max(H, W) / 480)))
    step = max(1, T // 200)
    ims = [Image.fromarray(np.ascontiguousarray(V[t, ::k, ::k])) for t in range(0, T, step)]
    ims[0].save(out / "xyt.gif", save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0)
