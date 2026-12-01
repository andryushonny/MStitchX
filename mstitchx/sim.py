"""A simulated sample, stage and camera: recordings with the truth kept beside them.

The sample is a picture in stage micrometres: faint substrate texture, lithography crosses on a lattice,
needle crystals in clusters, specks, and a patch of a periodic structure (identical cells every few um: the
case where two matches one period apart look equally good). The stage is told positions on its motor grid and
misses them as a real one does: a repeatability error per move, a backlash offset on rows run the other way,
a slow drift; it reports where it was told to go (no encoder), as mc-server does. The camera looks through a
known calibration (um/px, turn, mirror), adds noise, now and then a soft frame, and the stream drops some.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .plan import Snake
from .record import Writer


@dataclass
class Camera:
    w: int = 640
    h: int = 480
    um_per_px: float = 0.1
    turn_deg: float = 0.4
    flip_y: bool = True          # image rows go down, stage y goes up
    noise: float = 0.01          # of full scale, per exposure
    bits: int = 12
    exp_us: float = 20000.0
    fps: float = 8.0             # free-running, under 10 /s and not steady (the LAN link): the next frame after
                                 # the stage settles comes 0..1/fps later

    def matrix(self) -> np.ndarray:
        """frame px offset from the centre -> stage um"""
        t = math.radians(self.turn_deg)
        R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        return R @ np.diag([1.0, -1.0 if self.flip_y else 1.0]) * self.um_per_px


@dataclass
class StageModel:
    repeat_um: float = 0.3       # 1 sigma per move
    backlash_um: tuple = (1.2, 0.2)   # offset on X- rows
    drift_um_per_s: tuple = (0.002, -0.001)
    move_s: float = 0.15         # command latency (~150 ms on the ATR8300) + one step + settle
    reported_sigma_um: float = 1.5


@dataclass
class World:
    """The sample over [x0, x1] x [y0, y1] um, drawn at `wpp` um per pixel."""
    x0: float
    y0: float
    x1: float
    y1: float
    wpp: float = 0.05
    seed: int = 0
    crosses_pitch: float = 90.0
    img: np.ndarray = field(default=None, repr=False)
    control: list = field(default_factory=list)      # (name, x_um, y_um): independent points for the report

    def build(self, crystals: int = 40, periodic: bool = True):
        rng = np.random.default_rng(self.seed)
        W = int((self.x1 - self.x0) / self.wpp) + 1
        H = int((self.y1 - self.y0) / self.wpp) + 1
        img = np.full((H, W), 0.55, np.float32)
        # faint substrate texture (bare areas): almost nothing to match on
        tex = rng.normal(0, 1, (H // 8 + 2, W // 8 + 2)).astype(np.float32)
        tex = np.kron(tex, np.ones((8, 8), np.float32))[:H, :W]
        img += 0.004 * _blur(tex, 6)
        yy, xx = np.mgrid[0:H, 0:W]
        X = self.x0 + xx * self.wpp
        Y = self.y0 + yy * self.wpp
        # crosses: dark arms 5 um long each way, 0.25 um wide
        p = self.crosses_pitch
        for cx in np.arange(math.ceil(self.x0 / p) * p, self.x1, p):
            for cy in np.arange(math.ceil(self.y0 / p) * p, self.y1, p):
                arm = ((np.abs(X - cx) <= 5) & (np.abs(Y - cy) <= 0.125)) | ((np.abs(Y - cy) <= 5) & (np.abs(X - cx) <= 0.125))
                img[arm] = 0.25
                self.control.append((f"cross {cx:.0f},{cy:.0f}", cx, cy))
        # crystals: bright needles with a dark rim, in a few clusters
        centres = rng.uniform([self.x0, self.y0], [self.x1, self.y1], (max(1, crystals // 8), 2))
        for k in range(crystals):
            c = centres[k % len(centres)] + rng.normal(0, 6, 2)
            L, wd, a = rng.uniform(3, 9), rng.uniform(0.4, 1.0), rng.uniform(0, math.pi)
            u = (X - c[0]) * math.cos(a) + (Y - c[1]) * math.sin(a)
            v = -(X - c[0]) * math.sin(a) + (Y - c[1]) * math.cos(a)
            body = (np.abs(u) <= L / 2) & (np.abs(v) <= wd / 2)
            rim = (np.abs(u) <= L / 2 + 0.15) & (np.abs(v) <= wd / 2 + 0.15) & ~body
            img[rim] = 0.3
            img[body] = 0.9
            # its two ends: control points (lengths and angles through seams)
            self.control.append((f"crystal {k} end a", c[0] + L / 2 * math.cos(a), c[1] + L / 2 * math.sin(a)))
            self.control.append((f"crystal {k} end b", c[0] - L / 2 * math.cos(a), c[1] - L / 2 * math.sin(a)))
        # specks
        for _ in range(int((self.x1 - self.x0) * (self.y1 - self.y0) / 400)):
            c = rng.uniform([self.x0, self.y0], [self.x1, self.y1])
            r = rng.uniform(0.15, 0.5)
            img[(X - c[0]) ** 2 + (Y - c[1]) ** 2 <= r * r] = rng.uniform(0.3, 0.45)
        # a periodic patch: 1.2 um squares every 3 um
        if periodic:
            c = rng.uniform([self.x0 + 20, self.y0 + 20], [self.x1 - 40, self.y1 - 40])
            inside = (X >= c[0]) & (X <= c[0] + 18) & (Y >= c[1]) & (Y <= c[1] + 12)
            cell = ((np.mod(X - c[0], 3.0) < 1.2) & (np.mod(Y - c[1], 3.0) < 1.2)) & inside
            img[cell] = 0.8
        # optics: a little blur (the objective's resolution)
        self.img = _blur(img, 0.25 / self.wpp)
        return self

    @classmethod
    def from_image(cls, img, um_per_px: float, x0: float = 0.0, y0: float = 0.0):
        """A real picture as the sample (an exported map, a photo): grey 0..1, um_per_px its scale. Image row r
        is stage y0 + r um_per_px (as the drawn worlds)."""
        a = np.asarray(img, np.float32)
        if a.ndim == 3:
            a = a[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
        if a.max() > 1.5:
            a = a / 255.0
        H, W = a.shape
        w = cls(x0, y0, x0 + (W - 1) * um_per_px, y0 + (H - 1) * um_per_px, wpp=um_per_px)
        w.img = a
        return w

    def sample(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """the sample at stage points (um), bilinear"""
        fx = (X - self.x0) / self.wpp
        fy = (Y - self.y0) / self.wpp
        H, W = self.img.shape
        x0 = np.clip(np.floor(fx).astype(int), 0, W - 2)
        y0 = np.clip(np.floor(fy).astype(int), 0, H - 2)
        ax, ay = np.clip(fx - x0, 0, 1), np.clip(fy - y0, 0, 1)
        I = self.img
        return ((I[y0, x0] * (1 - ax) + I[y0, x0 + 1] * ax) * (1 - ay)
                + (I[y0 + 1, x0] * (1 - ax) + I[y0 + 1, x0 + 1] * ax) * ay)


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.3:
        return img
    h, w = img.shape
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
    g = np.exp(-2 * (math.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))
    return np.fft.irfft2(np.fft.rfft2(img) * g, s=img.shape).astype(np.float32)


def frame_of(world: World, cam: Camera, centre_um, rng, soft: bool = False) -> np.ndarray:
    """What the camera sees with its centre over centre_um (stage um)."""
    M = cam.matrix()
    v, u = np.mgrid[0:cam.h, 0:cam.w].astype(np.float64)
    du = u - (cam.w - 1) / 2
    dv = v - (cam.h - 1) / 2
    X = centre_um[0] + M[0, 0] * du + M[0, 1] * dv
    Y = centre_um[1] + M[1, 0] * du + M[1, 1] * dv
    img = world.sample(X, Y)
    if soft:
        img = _blur(img.astype(np.float32), 2.0)
    # vignetting and a fixed dust speck on the optics (the same in every frame)
    r2 = (du / cam.w) ** 2 + (dv / cam.h) ** 2
    img = img * (1 - 0.25 * r2) * (1 - 0.15 * np.exp(-((du - 100) ** 2 + (dv + 60) ** 2) / 50.0))
    img = img + rng.normal(0, cam.noise, img.shape)
    full = (1 << cam.bits) - 1
    return np.clip(img * full, 0, full).astype(np.uint16)


def record(folder, area=(0.0, 0.0, 160.0, 60.0), cam: Camera | None = None, stage: StageModel | None = None,
           col_steps: int = 1, row_steps: int = 4, drop: float = 0.02, soft: float = 0.02, seed: int = 1,
           one_way: bool = False, passes: int = 1, world: World | None = None, marked: bool = True):
    """A snake over `area` (x0, y0, x1, y1 um) on the motor grid (col_steps, row_steps motor steps apart),
    written as a recording. Returns (folder, world). `marked`: the operator has signed 2 crosses in MControl, so
    the session carries the lattice (stage -> drawing) as two hand-placed crosses give it: ~0.5 um and 0.1 deg off."""
    cam = cam or Camera()
    stage = stage or StageModel()
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = area
    fov = (cam.w * cam.um_per_px, cam.h * cam.um_per_px)
    if world is None:
        world = World(x0 - fov[0], y0 - fov[1], x1 + fov[0], y1 + fov[1], wpp=cam.um_per_px / 2, seed=seed).build()
    motor = 1 / 0.18
    plan = Snake(x0, y0, x1, y1, col_steps * motor, row_steps * motor, motor, lead=2, one_way=one_way)
    session = {"camera": {"w": cam.w, "h": cam.h, "um_per_px": cam.um_per_px, "turn_deg": cam.turn_deg,
                          "flip_y": cam.flip_y, "bits": cam.bits, "matrix": cam.matrix().tolist()},
               "stage": {"motor_um": motor, "reported_sigma_um": stage.reported_sigma_um, "encoder": False,
                         "backlash_max_um": 5.0, "latency_ms": 150.0},
               # what MControl passes from the sample's drawing: the crosses' pitch and size
               "drawing": {"pitch": [world.crosses_pitch, world.crosses_pitch], "arm_um": 5.0, "width_um": 0.25},
               "plan": {"area": list(area), "col_step_um": plan.col_step, "row_step_um": plan.row_step,
                        "one_way": one_way, "passes": passes},
               "source": "mstitchx.sim", "seed": seed}
    if marked:
        th = np.deg2rad(0.1)
        c_, s_ = np.cos(th), np.sin(th)
        session["drawing"].update({"origin": [0.0, 0.0], "cross_offset": [0.0, 0.0],
                                   "stage_to_drawing": [[c_, -s_, 0.4], [s_, c_, -0.3]]})
    wr = Writer(folder, session)
    t = 0
    fid = 0
    drift = np.zeros(2)
    for ps in range(passes):
        for p in plan.positions():
            cmd = np.array([p["x"], p["y"]])
            t += int((stage.move_s + rng.uniform(0, 1 / cam.fps)) * 1e9)
            drift = np.asarray(stage.drift_um_per_s) * t / 1e9
            truth = cmd + drift + rng.normal(0, stage.repeat_um, 2)
            if p["dir"] < 0:
                truth = truth + np.asarray(stage.backlash_um)
            wr.telemetry({"t0_ns": t - int(stage.move_s * 1e9), "t1_ns": t - int(0.05e9), "to_um": cmd.tolist(),
                          "source": "commanded"})
            if rng.random() < drop:
                wr.event({"t_ns": t, "event": "drop", "at_um": cmd.tolist()})
                continue
            is_soft = rng.random() < soft
            px = frame_of(world, cam, truth, rng, soft=is_soft)
            meta = {"id": fid, "t_exp_start": t, "t_exp_end": t + int(cam.exp_us * 1e3), "t_got": t + int(cam.exp_us * 1e3) + int(8e6),
                    "xyz_um": [float(cmd[0]), float(cmd[1]), 0.0], "xyz_source": "commanded-model",
                    "xyz_sigma_um": stage.reported_sigma_um, "moving": False, "exp_us": cam.exp_us, "gain": 1.0,
                    "row": p["row"], "dir": p["dir"], "col": p["col"], "pass": ps, "lead": p["lead"],
                    "approach": [p["dir"], 1, -1],
                    "z_um": 0.0, "optics": "sim", "truth_um": [float(truth[0]), float(truth[1])], "soft": is_soft}
            wr.frame(meta, px)
            t += int(cam.exp_us * 1e3)
            fid += 1
    wr.close()
    import json as _json
    from pathlib import Path as _P
    (_P(folder) / "control.json").write_text(_json.dumps([[n, float(x), float(y)] for n, x, y in world.control]))
    return folder, world
