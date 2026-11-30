"""Snake paths and the speed a scan may go at.

Two ways to move:
  * step-and-shoot on the motor's own grid (the ATR8300's controller moves in whole steps, 1/0.18 = 5.556 um,
    at its own fixed speed, with no encoder): the stage stops, settles, the camera takes the frame. Frames can be
    as close as one step: at 100x (~57 um field) that is ~90 % overlap along the row.
  * continuous: the stage runs at constant speed along the row and the camera runs free. Only where the stage's
    speed can be set low enough for the smear limit (see `smear_px`); on the ATR8300 it can not (3 mm/s fixed).

The numbers that decide a continuous scan (all along X, the row's direction):
    smear (px)         = v * t_exp / s_x                      v stage speed (um/s), t_exp exposure (s), s_x um/px
    frame spacing (um) = v / FPS                              at a fixed frame rate
    keyframe step (um) = FOV_x * (1 - overlap_x)              keyframes chosen by distance travelled
    row step (um)      = FOV_y * (1 - overlap_y)
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Snake:
    """Positions of a snake over [x0, x1] x [y0, y1] (stage um): rows along X, alternately X+ and X-, rows
    `row_step` apart; along a row every `col_step` (both on the motor grid of `motor_um`). Each position carries
    its row, direction and index; `lead` extra positions before each row's first frame let the stage take up its
    backlash in the row's own direction (those frames are kept, flagged lead=True)."""
    x0: float
    y0: float
    x1: float
    y1: float
    col_step: float
    row_step: float
    motor_um: float = 1 / 0.18
    lead: int = 2
    one_way: bool = False       # control experiment: every row X+ (back to the start of each row first)

    def positions(self):
        snap = lambda v: round(v / self.motor_um) * self.motor_um
        cs, rs = snap(self.col_step) or self.motor_um, snap(self.row_step) or self.motor_um
        nx = max(1, int(math.ceil((self.x1 - self.x0) / cs)) + 1)
        ny = max(1, int(math.ceil((self.y1 - self.y0) / rs)) + 1)
        out = []
        for r in range(ny):
            y = snap(self.y0 + r * rs)
            d = 1 if (self.one_way or r % 2 == 0) else -1
            cols = list(range(-self.lead, nx))
            for i, c in enumerate(cols):
                k = c if d > 0 else nx - 1 - c
                x = snap(self.x0 + k * cs)
                out.append({"x": x, "y": y, "row": r, "dir": d, "col": c, "lead": c < 0})
        return out


def smear_px(v_um_s: float, t_exp_s: float, um_per_px: float) -> float:
    return v_um_s * t_exp_s / um_per_px


def max_speed(t_exp_s: float, um_per_px: float, smear_limit_px: float = 0.3) -> float:
    """the fastest constant speed whose smear stays under the limit"""
    return smear_limit_px * um_per_px / t_exp_s


def continuous_budget(fov_um, um_per_px, t_exp_s, fps, overlap=(0.5, 0.5), smear_limit_px=0.3,
                      drop_rate=0.05, pos_sigma_um=0.5):
    """Everything a continuous row asks of the hardware, for the record (example in the design)."""
    v = min(max_speed(t_exp_s, um_per_px, smear_limit_px), fps * fov_um[0] * (1 - overlap[0]) / 3.0)
    spacing = v / fps
    key = fov_um[0] * (1 - overlap[0])
    row = fov_um[1] * (1 - overlap[1])
    # frames per keyframe step: at least 3 so a dropped frame or a soft one still leaves a usable one nearby
    per_key = key / spacing
    return {
        "speed_um_s": v, "smear_px": smear_px(v, t_exp_s, um_per_px), "frame_spacing_um": spacing,
        "keyframe_step_um": key, "row_step_um": row, "frames_per_keyframe": per_key,
        "keyframe_survives_drop": 1 - drop_rate ** max(1, int(per_key)),
        "position_blur_px": pos_sigma_um / um_per_px,
    }


def step_and_shoot(fov_um, overlap_y=0.5, col_um=1 / 0.18, latency_s=0.15, settle_s=0.0, exp_s=0.02, fps=8.0,
                   fps_max=10.0):
    """The pace of a snake on the motor's steps (the ATR8300): per frame the command latency (~150 ms), the
    step itself (one 5.6 um step at 3 mm/s: ~2 ms), the settle, then the first free-running frame whose exposure
    starts after that: on average half a frame period later, plus the exposure. The camera stream is under
    10 frames/s and not steady (the LAN link): fps is capped at fps_max."""
    fps = min(fps, fps_max)
    move = col_um / 3000.0
    per = latency_s + move + settle_s + 0.5 / fps + exp_s
    row_um = fov_um[1] * (1 - overlap_y)
    um2_per_s = col_um * row_um / per
    return {"s_per_frame": round(per, 4), "frames_per_s": round(1 / per, 3),
            "frames_per_mm2": round(1e6 / (col_um * row_um)), "mm2_per_hour": round(um2_per_s * 3600 / 1e6, 4),
            "time_budget_per_frame_s": round(per, 4)}
