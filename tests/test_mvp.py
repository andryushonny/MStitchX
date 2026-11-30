"""The minimal end-to-end chain: a simulated snake (two rows and a bit) -> phase correlation -> the XY graph ->
the panorama -> the report against the truth."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mstitchx import report
from mstitchx.match import PhaseCorr, prepare
from mstitchx.online import OnlineStitcher
from mstitchx.plan import Snake, continuous_budget
from mstitchx.record import Recording
from mstitchx.sim import Camera, record


@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    folder = tmp_path_factory.mktemp("rec")
    cam = Camera(w=320, h=240, um_per_px=0.1)
    record(folder, area=(0, 0, 60, 24), cam=cam, col_steps=1, row_steps=2, drop=0.0, soft=0.0, seed=3)
    return Recording.open(folder)


def test_snake_on_the_motor_grid():
    pos = Snake(0, 0, 30, 12, 5.556, 11.11, lead=1).positions()
    rows = sorted({p["row"] for p in pos})
    assert rows == [0, 1, 2]
    xs0 = [p["x"] for p in pos if p["row"] == 0]
    xs1 = [p["x"] for p in pos if p["row"] == 1]
    assert xs0 == sorted(xs0) and xs1 == sorted(xs1, reverse=True)          # X+ then X-
    step = 1 / 0.18
    assert all(abs(p["x"] / step - round(p["x"] / step)) < 1e-9 for p in pos)


def test_phase_correlation_measures_a_known_shift(rec):
    M = np.asarray(rec.session["camera"]["matrix"])
    Mi = np.linalg.inv(M)
    errs = []
    for i in range(4, 10):
        a, b = rec.frames[i], rec.frames[i + 1]
        if a.meta["row"] != b.meta["row"]:
            continue
        true = Mi @ (np.subtract(b.meta["truth_um"], a.meta["truth_um"]))
        m = PhaseCorr().match_prepared(prepare(a.image()), prepare(b.image()), Mi @ (b.xy - a.xy), 30)
        if m.ok:
            errs.append(np.hypot(*(m.d - true)))
    assert len(errs) >= 3 and np.median(errs) < 0.1, errs


def test_two_rows_end_to_end(rec, tmp_path):
    st = OnlineStitcher(rec.session, PhaseCorr(), flat_frames=12)
    for f in rec.replay():
        st.add(f)
    st.finish()
    rep = report.build(st, rec)
    t = rep["truth"]
    # frames: a few hundredths of a um where the pictures hold them; across the row seams likewise
    assert t["held_by_pictures_um"]["median"] < 0.03, report.text(rep)
    assert t["across_seams_um"]["n"] > 5 and t["across_seams_um"]["median"] < 0.03, report.text(rep)
    # the stage alone is far worse (that is what the pictures are for)
    assert t["stage_alone_um"]["median"] > 5 * t["held_by_pictures_um"]["median"]
    # backlash of the X- rows found (the simulator's is (1.2, 0.2) um); on this small recording (two short rows,
    # 320 x 240 frames, many frames over bare substrate) the estimate scatters by ~0.1-0.15 um with the stage's
    # random misses (0.3 um per move)
    assert abs(rep["graph"]["backlash_um"][0] - 1.2) < 0.35
    out = st.canvas.save(tmp_path / "map")
    man = json.loads((out / "manifest.json").read_text())
    assert man["tiles"] and man["made_by"] == "mstitchx"


def test_budget_numbers():
    b = continuous_budget((57.0, 43.0), 0.044, 0.02, 30.0, (0.5, 0.5))
    assert b["smear_px"] <= 0.3 + 1e-9
    assert abs(b["row_step_um"] - 21.5) < 1e-9


def test_protocol_round_trip(rec, tmp_path):
    """MControl's side as a script: hello, start, frames by path, finish -> a map and a report come back."""
    import io
    from mstitchx.protocol import Server
    out = io.StringIO()
    s = Server(out)
    s.handle({"type": "hello", "version": "test"})
    s.handle({"type": "start", "rec": str(rec.folder), "out": str(tmp_path / "map"), "session": rec.session,
              "matcher": "pc"})
    for f in rec.frames:
        s.handle({"type": "frame", "path": str(f.path), "meta": f.meta})
    s.handle({"type": "finish"})
    msgs = [json.loads(l) for l in out.getvalue().splitlines()]
    kinds = [m["type"] for m in msgs]
    assert kinds[0] == "hello" and "result" in kinds, kinds
    res = next(m for m in msgs if m["type"] == "result")
    assert (Path(res["map"]) / "manifest.json").exists()
    assert res["report"]["graph"]["frames"] == len(rec.frames)
