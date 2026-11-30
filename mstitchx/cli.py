"""mstitchx sim | run | serve | budget

    mstitchx sim OUT [--area x0 y0 x1 y1] [--rows-step N] [--one-way] [--passes N] [--drop P]
    mstitchx run REC --out DIR [--matcher pc|xfeat|xfeat*] [--speed X] [--drop P]   replay -> stitch -> report
    mstitchx serve                                   JSON lines on stdin/stdout: MControl's channel (protocol.py)
    mstitchx budget --fov 57 43 --umpp 0.044 --exp-ms 20 --fps 30           continuous-scan numbers
"""
from __future__ import annotations

import argparse
import json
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
    r = sub.add_parser("run", help="replay a recording through the live stitcher, save the panorama and a report")
    r.add_argument("rec", type=Path)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--matcher", default="pc")
    r.add_argument("--speed", type=float, default=0.0, help="times real time (0: as fast as it goes)")
    r.add_argument("--drop", type=float, default=0.0, help="extra share of frames lost on the way")
    r.add_argument("--no-canvas", action="store_true")
    b = sub.add_parser("budget", help="what a continuous row asks of the hardware")
    b.add_argument("--fov", type=float, nargs=2, required=True, help="field of view, um")
    b.add_argument("--umpp", type=float, required=True)
    b.add_argument("--exp-ms", type=float, required=True)
    b.add_argument("--fps", type=float, required=True)
    b.add_argument("--overlap", type=float, nargs=2, default=[0.5, 0.5])
    sub.add_parser("serve", help="MControl's channel (JSON lines on stdin/stdout)")
    a = ap.parse_args(argv)

    if a.cmd == "sim":
        from .sim import record
        record(a.out, area=tuple(a.area), col_steps=a.col_steps, row_steps=a.row_steps, drop=a.drop, seed=a.seed,
               one_way=a.one_way, passes=a.passes)
        print(f"recorded -> {a.out}")
    elif a.cmd == "run":
        from . import report
        from .match import get
        from .online import OnlineStitcher
        from .record import Recording
        rec = Recording.open(a.rec)
        st = OnlineStitcher(rec.session, get(a.matcher), canvas=not a.no_canvas)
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
            st.canvas.save(a.out / "map", doubt=[[k, why] for k, why in st.flags])
        (a.out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
        print(report.text(rep))
        print(f"{rep['frames_per_s']} frames/s -> {a.out}")
    elif a.cmd == "budget":
        from .plan import continuous_budget
        print(json.dumps(continuous_budget(a.fov, a.umpp, a.exp_ms / 1000, a.fps, a.overlap), indent=1))
    elif a.cmd == "serve":
        from .protocol import serve
        serve(sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
