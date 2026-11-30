"""The same recording through several matchers, one table: how true, how many pairs accepted, how fast.

    python -m mstitchx.bench REC pc xfeat xfeat*
"""
from __future__ import annotations

import json
import sys
import time

from . import report
from .match import get
from .online import OnlineStitcher
from .record import Recording


def run(rec_dir, names):
    rec = Recording.open(rec_dir)
    rows = []
    for name in names:
        st = OnlineStitcher(rec.session, get(name), canvas=False)
        t = time.perf_counter()
        for f in rec.replay():
            st.add(f)
        st.finish()
        wall = time.perf_counter() - t
        rep = report.build(st, rec)
        t_ = rep.get("truth", {})
        pairs = rep["pairs"]
        ok = sum(v["ok"] for v in pairs.values())
        tot = sum(v["ok"] + v["rejected"] + v["doubtful"] for v in pairs.values())
        rows.append({"matcher": st.matcher.name, "frames": rep["frames"], "pairs_ok": ok, "pairs": tot,
                     "held_median_um": t_.get("held_by_pictures_um", {}).get("median"),
                     "held_p95_um": t_.get("held_by_pictures_um", {}).get("p95"),
                     "seams_p95_um": t_.get("across_seams_um", {}).get("p95"),
                     "stage_only_frames": t_.get("stage_only_frames"), "islands": rep["graph"]["islands"],
                     "s_per_frame": round(wall / max(rep["frames"], 1), 2)})
    return rows


if __name__ == "__main__":
    rows = run(sys.argv[1], sys.argv[2:] or ["pc"])
    keys = list(rows[0].keys())
    print(" | ".join(keys))
    for r in rows:
        print(" | ".join(f"{r[k]:.4f}" if isinstance(r[k], float) else str(r[k]) for k in keys))
    print(json.dumps(rows))
