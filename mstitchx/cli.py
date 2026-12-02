"""mstitchx sim | run | slice | serve | budget | gpu

    mstitchx sim OUT [--area x0 y0 x1 y1] [--rows-step N] [--one-way] [--passes N] [--drop P]
    mstitchx run REC --out DIR [--matcher neural|neural-mnn|pc-gpu|pc] [--speed X] [--drop P]   replay -> stitch -> report
        REC: a MStitchX recording, or a scan folder MControl already made (r000_c000.npy/.json ...; the
        profile.json beside the frames, or --profile)
    mstitchx slice REC RUN --region x0 y0 x1 y1 --out DIR [--umpp S] [--every N]   the (x, y, t) volume
    mstitchx gpu                                     what the card is and what it does per frame (a quick benchmark)
    mstitchx serve                                   JSON lines on stdin/stdout: MControl's channel (protocol.py)
    mstitchx budget --fov 57 43 --umpp 0.044 --exp-ms 20 --fps 30           continuous-scan numbers
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import sys
import time
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mstitchx")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sim", help="a simulated snake scan, recorded with its truth")
    s.add_argument("out", type=Path)
    s.add_argument("--area", type=float, nargs=4, default=[0, 0, 160, 50])
    s.add_argument("--col-steps", type=int, default=1, help="motor steps between frames along a row")
    s.add_argument("--row-steps", type=int, default=4, help="motor steps between rows")
    s.add_argument("--one-way", action="store_true")
    s.add_argument("--passes", type=int, default=1)
    s.add_argument("--drop", type=float, default=0.02)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--unmarked", action="store_true", help="no crosses signed by the operator: no lattice")
    r = sub.add_parser("run", help="replay a recording through the live stitcher, save the panorama and a report")
    r.add_argument("rec", type=Path)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--matcher", default="neural")
    r.add_argument("--speed", type=float, default=0.0, help="times real time (0: as fast as it goes)")
    r.add_argument("--drop", type=float, default=0.0, help="extra share of frames lost on the way")
    r.add_argument("--no-canvas", action="store_true")
    r.add_argument("--profile", type=Path, default=None, help="for a MControl scan without profile.json beside it")
    r.add_argument("--sigma-um", type=float, default=None, help="how far the stage may be off (default: the profile's repeatability)")
    sl = sub.add_parser("slice", help="the scan as a volume (x, y, t): 2D surface + time")
    sl.add_argument("rec", type=Path)
    sl.add_argument("run", type=Path)
    sl.add_argument("--region", type=float, nargs=4, required=True, help="x0 y0 x1 y1, stage um")
    sl.add_argument("--umpp", type=float, default=None, help="um per pixel of the volume (default: the camera's)")
    sl.add_argument("--every", type=int, default=1)
    sl.add_argument("--out", type=Path, required=True)
    sub.add_parser("gpu", help="the card and a quick benchmark")
    ex = sub.add_parser("explain", help="why two frames were put where they are: a picture per pair")
    ex.add_argument("rec", type=Path)
    ex.add_argument("--pair", type=int, nargs=2, action="append", required=True, metavar=("A", "B"))
    ex.add_argument("--matcher", default="neural")
    ex.add_argument("--profile", type=Path, default=None)
    ex.add_argument("--out", type=Path, required=True)
    rp = sub.add_parser("repeat", help="two scans of the same place: how far they disagree on the sample's own marks")
    rp.add_argument("run_a", type=Path)
    rp.add_argument("run_b", type=Path)
    tm = sub.add_parser("to-mcontrol", help="a recording written as a MControl scan folder (for MStitch)")
    tm.add_argument("rec", type=Path)
    tm.add_argument("out", type=Path)
    cp = sub.add_parser("compare", help="MStitch and MStitchX against the truth of a simulated recording")
    cp.add_argument("rec", type=Path)
    cp.add_argument("--scan", type=Path, help="the folder made by to-mcontrol")
    cp.add_argument("--mstitch", type=Path, help="MStitch's map folder (poses.csv)")
    cp.add_argument("--mstitchx", type=Path, nargs="*", default=[], help="MStitchX run folders (poses.json)")
    b = sub.add_parser("budget", help="what a continuous row asks of the hardware")
    b.add_argument("--fov", type=float, nargs=2, required=True, help="field of view, um")
    b.add_argument("--umpp", type=float, required=True)
    b.add_argument("--exp-ms", type=float, required=True)
    b.add_argument("--fps", type=float, required=True)
    b.add_argument("--overlap", type=float, nargs=2, default=[0.5, 0.5])
    rr = sub.add_parser("rerender", help="a map drawn again with the frames where MControl's editor put them")
    rr.add_argument("frames"); rr.add_argument("map")
    sub.add_parser("serve", help="MControl's channel (JSON lines on stdin/stdout)")
    a = ap.parse_args(argv)

    if a.cmd == "sim":
        from .sim import record
        record(a.out, area=tuple(a.area), col_steps=a.col_steps, row_steps=a.row_steps, drop=a.drop, seed=a.seed,
               one_way=a.one_way, passes=a.passes, marked=not a.unmarked)
        print(f"recorded -> {a.out}")
    elif a.cmd == "run":
        from . import report
        from .match import get
        from .online import OnlineStitcher
        from .record import Recording
        rec = Recording.open(a.rec, a.profile, a.sigma_um)
        print(f"{len(rec.frames)} frames, {rec.session['camera']['w']} x {rec.session['camera']['h']} px, "
              f"{rec.session['camera']['um_per_px']:.4f} um/px")
        try:
            matcher = get(a.matcher)
        except Exception as e:
            print(f"matcher {a.matcher} unavailable ({type(e).__name__}: {e}); phase correlation on the CPU")
            matcher = get("pc")
        st = OnlineStitcher(rec.session, matcher, canvas=not a.no_canvas)
        t = time.perf_counter()
        for f in rec.replay(a.speed, a.drop):
            st.add(f)
        st.finish()
        wall = time.perf_counter() - t
        world = None
        cj = a.rec / "control.json"
        if cj.exists():
            class _W:            # control points only (the simulator's truth)
                control = [tuple(c) for c in json.loads(cj.read_text())]
            world = _W()
        rep = report.build(st, rec, world)
        rep["wall_s"] = round(wall, 2)
        rep["frames_per_s"] = round(len(st.graph.nodes) / max(wall, 1e-9), 2)
        a.out.mkdir(parents=True, exist_ok=True)
        if st.canvas is not None:
            from . import report as _rep
            st.canvas.save(a.out / "map", doubt=[[k, why] for k, why in st.flags], extra=_rep.manifest_extra(st))
        (a.out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
        from .slice import save_poses
        save_poses(st, a.out / "poses.json")
        from .explain import report as explain_report
        explain_report(st, a.out / "explain")
        print(report.text(rep))
        print(f"{rep['frames_per_s']} frames/s -> {a.out}")
    elif a.cmd == "slice":
        from .slice import build
        print(json.dumps(build(a.rec, a.run, a.region, a.umpp, a.every, a.out), indent=1))
    elif a.cmd == "explain":
        from .explain import explain_pairs
        for p, mt in explain_pairs(a.rec, [tuple(x) for x in a.pair], a.matcher, a.out, a.profile):
            print(p, "accepted" if mt.ok else "rejected", np.round(mt.d, 3).tolist())
    elif a.cmd == "repeat":
        from .repeat import compare as rcompare
        print(json.dumps(rcompare(a.run_a, a.run_b), indent=1))
    elif a.cmd == "to-mcontrol":
        from .compare import to_mcontrol
        print(to_mcontrol(a.rec, a.out))
    elif a.cmd == "compare":
        from .compare import compare, table
        rows = compare(a.rec, a.scan, a.mstitch, [(f"MStitchX {p.name}", p) for p in a.mstitchx])
        print(table(rows))
        print(json.dumps(rows, indent=1))
    elif a.cmd == "gpu":
        from .gpu.bench import main as gmain
        gmain()
    elif a.cmd == "budget":
        from .plan import continuous_budget
        print(json.dumps(continuous_budget(a.fov, a.umpp, a.exp_ms / 1000, a.fps, a.overlap), indent=1))
    elif a.cmd == "rerender":
        from .rerender import rerender
        print(rerender(a.frames, a.map))
    elif a.cmd == "serve":
        from .protocol import serve
        serve(sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
