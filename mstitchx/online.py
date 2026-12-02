"""The live loop: frames in, pairs matched, the graph solved, the panorama redrawn where it changed.

    for frame in stream:                                  # acquisition never waits for this loop
        if not sharp(frame): keep it, mark soft, continue  (a bridge later if a gap needs it)
        node = graph.add(frame, stage reading)
        for prev in along_row(frame, k_back):              # 1, 2, 4 frames back: several baselines
            add_pair(prev, frame, "row")
        for other in across(frame):                         # frames of other rows / passes the stage says overlap
            add_pair(other, frame, "cross" | "pass")
        x0 = best accepted pair's prediction (or the stage) # the preview needs a place now
        canvas.set(frame, x0)
        every solve_every frames, and at each row's end:
            graph.solve(warm start)                         # all frames may move; tiles they touch get dirty
            canvas.move(all moved frames)
        canvas.flush(max_tiles)                             # the preview skips work when behind, never queues
        flags: a frame with no accepted pair, a doubtful pair, a gap in coverage -> the reshoot queue

On the card (a matcher with `match_many`, `mstitchx.gpu.engine`): the frame goes up once (band-pass, XFeat),
then all its partners at once - every frame the current estimates say overlaps it enough (along the row, other
rows, earlier passes), most valuable first, as many as fit in the time until the next frame (the frame rate is
measured from the frames' own timestamps: it is under 10 /s and not steady); keypoint tracks through time go to
the graph as landmarks. Frames are not kept in memory: the card keeps what it needs and reads the rest back from
the recording.

CPU path: matching runs in a thread pool; the queue in front of it is bounded: when it is full, frames are still recorded
(the recording is complete) but the live loop thins them, and says so (status 'behind'); the offline pass then
uses them all."""
from __future__ import annotations

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import objects as objmod
from .crosses import Lattice, find_crosses, held_out
from .canvas import TiledCanvas, colour_half
from .graph import PoseGraph
from .match import prepare


def sharpness(img) -> float:
    """the finest detail against the middle scales: a frame out of focus loses the first, keeps the second;
    a frame of bare substrate (only noise) is not taken for a soft one, as a plain gradient measure would"""
    from .match.base import _blur
    g = np.asarray(img, np.float64)
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    mid = _blur(g, 1.5) - _blur(g, 4.0)
    return float(lap.var() / max(mid.var(), 1e-9))


def _fine_ratio(A, B, d) -> float:
    """fine-scale energy of B over its overlap with A, against A's over the same place"""
    from .match.base import overlap_box
    x0, y0, x1, y1 = overlap_box(A.shape, B.shape, d, inset=4)
    if x1 - x0 < 32 or y1 - y0 < 32:
        return 1.0
    ix, iy = int(round(d[0])), int(round(d[1]))
    b = B[y0:y1, x0:x1]
    a = A[y0 + iy:y1 + iy, x0 + ix:x1 + ix]
    if a.shape != b.shape:
        return 1.0
    f = lambda v: (v[1:-1, 1:-1] * 4 - v[:-2, 1:-1] - v[2:, 1:-1] - v[1:-1, :-2] - v[1:-1, 2:]).var()
    return float(f(b) / max(f(a), 1e-12))


class OnlineStitcher:
    def __init__(self, session: dict, matcher, k_back=(1, 2, 4), cross_max: int = 3, min_overlap: float = 0.2,
                 solve_every: int = 5, threads: int = 4, preview_tiles: int = 8, sharp_drop: float = 0.6,
                 radius_um: float | None = None, canvas: bool = True, flat_frames: int = 24):
        cam = session["camera"]
        self.M = np.asarray(cam["matrix"], float)
        self.Minv = np.linalg.inv(self.M)
        self.w, self.h = cam["w"], cam["h"]
        self.s = cam["um_per_px"]
        st = session.get("stage", {})
        sig = st.get("reported_sigma_um", 1.5)
        self.backlash_max_um = float(st.get("backlash_max_um", 5.0))
        # the stage may miss by its repeatability; a frame approached from the minus side also by its backlash,
        # until the graph has measured it (then the prediction carries it)
        self.radius_px = (radius_um if radius_um else 4 * sig + 1.0) / self.s
        self.radius_bl = self.backlash_max_um / self.s
        self.b_known = False
        self.matcher = matcher
        self.engine = hasattr(matcher, "match_many")
        gdev = getattr(matcher, "dev", None) if self.engine else None
        self.graph = PoseGraph(self.M, sigma_stage_um=sig, frame_size=(self.w, self.h), dev=gdev,
                               sigma_backlash_um=max(self.backlash_max_um, 1.0))
        self.frames = {}               # key -> Frame (pixels dropped once used, read back when needed)
        self.t0 = None
        self.dt = None                 # time between frames (s), running
        self.t_prev = None
        self.k_back, self.cross_max, self.min_overlap = k_back, cross_max, min_overlap
        self.solve_every = solve_every
        self.pool = ThreadPoolExecutor(max_workers=threads)
        self.preview_tiles = preview_tiles
        # objects (crosses, crystals, dirt) per frame: the map takes each whole from one frame
        self.registry = objmod.Registry(self.M, (self.w, self.h))
        self.obj_jobs = {}
        self.small = {}                # key -> grey / 8 (the overlaps' brightness: one gain per frame)
        self.gain_edges = []           # (ka, kb, log(mean_a / mean_b))
        self.bits = cam.get("bits")
        # the lithography crosses: the map's ruler (MControl's drawing when the sample's lattice is known)
        design = session.get("drawing") or {}
        if not design and session.get("lattice"):
            design = {"pitch": session["lattice"].get("pitch_um")}
        self.lattice = Lattice(design)
        self.arm_um = float(design.get("arm_um", 5.0))
        self.width_um = float(design.get("width_um", 0.2))
        self.cross_seen = {}           # key -> [(u, v)] cross centres in the frame (px)
        self.graph.design_scale = self.lattice.design_scale()
        self.canvas = TiledCanvas(self.M, (self.h, self.w), self.s, load=self._colour, registry=self.registry) if canvas else None
        # a draft (phase correlation, an overview): the map in grey
        self.draft = bool(session.get("draft"))
        if self.canvas is not None:
            self.canvas.grey = self.draft
        self.prep = None
        if self.engine and getattr(matcher, "store", None) is not None:
            # the card does everything to a frame before matching it (and draws the map): the CPU reads files,
            # labels the object masks, refines a few cross candidates on small crops, keeps the books
            from .gpu.frameprep import FramePrep
            self.prep = FramePrep(matcher.dev)
            matcher.store.load = self._grey
            if self.canvas is not None:
                self._canvas_gpu()
        self.prepared = {}             # key -> band-passed image (for the classical matcher)
        self.images = {}
        self.rows: dict = {}           # (pass, row) -> [keys in arrival order]
        self.sharp = deque(maxlen=50)
        self.sharp_drop = sharp_drop
        self.soft: list = []
        self.flags: list = []          # (key, reason): frames that did not come right
        self.retakes: dict = {}        # original key -> [keys of its retakes] (MControl's pass back along the snake)
        self.replaced: set = set()     # originals a held retake stands in for: out of the map and the counts
        self.requests: list = []       # (op, args): asked of MControl (exposure, ...)
        from collections import OrderedDict
        self.half_grey = OrderedDict()
        self.n = 0
        self.t_match = 0.0
        self.t_prep = 0.0
        self.t_render = 0.0
        self.t_solve = 0.0
        self.fov = np.abs(self.M) @ np.array([self.w, self.h])
        # the optics' own pattern (vignetting, dust on the optics: the same pixel in every frame) out, before
        # anything is matched: else it is in both frames of a pair and pulls their match towards no shift.
        # The first flat_frames frames (the sample moves under them) give it; the live loop starts after them.
        self.flat = None
        self.flat_frames = flat_frames
        self.stage_of = {}
        self.held = []

    def _canvas_gpu(self):
        if self.prep is not None and self.canvas is not None:
            from .gpu.render import GpuRender
            self.canvas.gpu = GpuRender(self.prep, self._raw_meta)

    def _raw_meta(self, key):
        f = self.frames[key]
        return f.raw(), str(f.meta.get("fmt", "")), f.meta.get("bits", self.bits)

    def _grey_t(self, frame):
        """a frame's grey on the card (flat field out)"""
        return self.prep.grey(self.prep.upload(frame.raw()), str(frame.meta.get("fmt", "")))

    def _radius(self, na, nb):
        if self.b_known or not (min(na.approach) < 0 or min(nb.approach) < 0):
            return self.radius_px
        return self.radius_px + self.radius_bl

    def unheld(self, older_than: int = 0):
        """frames no pair or cross ties to the rest (placed by the stage alone), not among the newest
        older_than frames (their neighbours may still come)"""
        h = self.graph.held()
        nodes = self.graph.nodes
        return [n.key for i, n in enumerate(nodes[:max(0, len(nodes) - older_than)]) if not h[i] and n.key not in self.replaced]

    def supersede(self):
        """an original that was bad (on the stage alone, or soft) gives way to a retake of it that is held by the
        pictures (and sharp): out of the map, its flags gone"""
        if not self.retakes:
            return
        h = self.graph.held()
        idx = self.graph.index
        soft = set(self.soft)
        for orig, takes in self.retakes.items():
            if orig in self.replaced or orig not in idx:
                continue
            good = [k for k in takes if k in idx and h[idx[k]] and k not in soft]
            bad = (not h[idx[orig]]) or orig in soft
            # a good retake stands in for a bad original; retakes no better than the original are dropped (one
            # place counts once)
            drop = [orig] if (good and bad) else ([k for k in takes if k in idx and k not in good] if bad else [])
            for k in drop:
                self.replaced.add(k)
                if self.canvas is not None and k in self.canvas.frames:
                    x = self.canvas.frames.pop(k)
                    self.canvas.soft.discard(k)
                    half = self.canvas.half
                    self.canvas.mark_box((x[0] - half[0], x[1] - half[1], x[0] + half[0], x[1] + half[1]))
        self.flags = [f for f in self.flags if f[0] not in self.replaced]

    def wanted(self) -> list:
        """frames to take again on the pass back: on the stage alone (no picture ties them) or soft, and not
        stood in for by a good retake. [{id, why, x, y}]"""
        self.supersede()
        soft = set(self.soft) - self.replaced
        out = []
        for k in self.unheld():
            out.append((k, "no pair accepted: placed by the stage alone"))
        for k in soft:
            if k not in {o[0] for o in out}:
                out.append((k, "soft: out of focus against its neighbours"))
        return [{"id": int(k), "why": w, "x": float(self.stage_of[k][0]), "y": float(self.stage_of[k][1])} for k, w in out if k in self.stage_of]

    def summary(self) -> dict:
        """what the log says every few frames: how well it goes"""
        g = self.graph
        n = len(g.nodes)
        h = g.held() if n else np.zeros(0, bool)
        keys = [nd.key for nd in g.nodes]
        live = [i for i, k in enumerate(keys) if k not in self.replaced]
        ok = sum(e.state == "ok" for e in g.edges)
        rej = sum(e.state == "rejected" for e in g.edges)
        meth = {k: v for k, v in (g.stats.get("pairs_by_method") or {}).items() if v}
        r = [e.resid_px for e in g.edges if e.state == "ok" and np.isfinite(e.resid_px)]
        rms = float(np.sqrt(np.mean(np.square(r)))) * self.s if r else None
        return {"frames": len(live), "held": int(sum(h[i] for i in live)), "stage_only": int(sum(not h[i] for i in live)),
                "soft": len(set(self.soft) - self.replaced), "replaced": sum(k in self.retakes for k in self.replaced), "pairs_ok": ok, "pairs_rejected": rej,
                "by_method": meth, "islands": g.stats.get("islands"), "rms_um": rms,
                "s_match": round(self.t_match / max(n, 1), 3), "s_prep": round(self.t_prep / max(n, 1), 3),
                "s_solve": round(self.t_solve, 1), "crosses": (g.stats.get("crosses") or {}).get("nodes")}

    def _exposure_check(self, key, meta, img=None, sat=None, med=None, top=None):
        """over- or under-exposed (criterion: stable under wrong exposure): asked to fix, not silently used.
        Saturated: > 0.5 % of pixels at the top; dark: the median under 6 % of the range. One request per
        direction until the frames come right again."""
        if img is not None:
            bits = int(meta.get("bits") or self.bits or (8 if img.max() <= 255 else 12))
            top = 2.0 ** bits - 1
            sat = float(np.mean(img >= 0.98 * top))
            med = float(np.median(img[::4, ::4]))
        exp_ms = float(meta.get("exp_us", 20000.0)) / 1000.0
        want = None
        if sat > 0.02:
            want = ("down", round(exp_ms * 0.8, 3), f"{sat * 100:.1f} % of pixels saturated")
        elif med < 0.03 * top:
            want = ("up", round(exp_ms * 1.25, 3), f"median {med / top * 100:.1f} % of the range")
        # gently: only after 10 frames in a row wrong the same way, 50 frames at least between two asks, at
        # most 2 asks in a scan and never back the other way (a sample both bright and dark is left alone)
        st = getattr(self, "_exp", None) or {"run": 0, "dir": None, "last": -10 ** 9, "asked": 0, "first": None}
        self._exp = st
        st["run"] = st["run"] + 1 if want and want[0] == st["dir"] else (1 if want else 0)
        st["dir"] = want[0] if want else None
        if (want and st["run"] >= 10 and self.n - st["last"] >= 50 and st["asked"] < 2
                and st["first"] in (None, want[0])):
            st["last"], st["asked"], st["first"], st["run"] = self.n, st["asked"] + 1, want[0], 0
            self.requests.append(("exposure", {"ms": want[1], "why": f"frame {key}: {want[2]}"}))

    def _colour(self, key):
        """a frame's half-resolution colour, flat-fielded (for the map)"""
        f = self.frames[key]
        c = colour_half(f.raw(), str(f.meta.get("fmt", "")), f.meta.get("bits", self.bits))
        if self.flat is not None:
            fh = self.flat[:2 * c.shape[0], :2 * c.shape[1]].reshape(c.shape[0], 2, c.shape[1], 2).mean((1, 3))
            c = c / np.maximum(fh / max(float(np.mean(fh)), 1e-9), 0.05)[..., None]
        return c

    def _gain_edge(self, ka, kb, d):
        """log(mean_a / mean_b) over the overlap at d (from the eighth-size greys)"""
        a, b = self.small.get(ka), self.small.get(kb)
        if a is None or b is None:
            return
        dx, dy = int(round(d[0] / 8)), int(round(d[1] / 8))
        h, w = b.shape
        x0, y0, x1, y1 = max(0, -dx), max(0, -dy), min(w, w - dx), min(h, h - dy)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        ma = float(a[y0 + dy:y1 + dy, x0 + dx:x1 + dx].mean())
        mb = float(b[y0:y1, x0:x1].mean())
        if ma > 0 and mb > 0:
            self.gain_edges.append((ka, kb, np.log(ma / mb)))

    def _gains(self):
        """one gain per frame: g_b / g_a = mean_a / mean_b on every accepted overlap (log, least squares, each
        frame weakly held at 1)"""
        from .graph import solve_rows
        idx = self.graph.index
        rows_I, rows_C, rhs = [], [], []
        for ka, kb, r in self.gain_edges:
            if ka in idx and kb in idx:
                rows_I.append([idx[kb], idx[ka]])
                rows_C.append([1 / 0.01, -1 / 0.01])
                rhs.append(r / 0.01)
        N = len(self.graph.nodes)
        for k in range(N):
            rows_I.append([k, k])
            rows_C.append([1 / 0.5, 0.0])
            rhs.append(0.0)
        x = solve_rows(np.array(rows_I), np.array(rows_C), np.ones(len(rhs)), np.array(rhs), N)
        x -= np.median(x)
        return {n.key: float(np.exp(x[i])) for i, n in enumerate(self.graph.nodes)}

    def _detect(self, img):
        """a frame's objects, and the crosses among them (looked for only where an object has a cross's size:
        cheap, and a crystal's edge is never taken for an arm)"""
        objs = objmod.find(img, self.s)
        crosses = []
        L = int(0.8 * self.arm_um / self.s)
        try:
            # where: arms along the frame's axes only, a lower bar (fast: one pass); then each place again with the
            # arms turned up to +-4 deg and the full bar (a crop round it: cheap)
            cand = find_crosses(img, self.s, self.arm_um, self.width_um, angles=np.array([0.0]), z_min=4.0)
        except Exception:
            cand = []
        for c in cand:
            m = 5 * L + 8                  # the crop mostly background: the noise is measured on it
            X0, Y0 = max(0, int(c.u) - m), max(0, int(c.v) - m)
            X1, Y1 = min(img.shape[1], int(c.u) + m), min(img.shape[0], int(c.v) + m)
            try:
                found = find_crosses(img[Y0:Y1, X0:X1], self.s, self.arm_um, self.width_um)
            except Exception:
                found = []
            if not found and c.z >= 8.0:
                found = [type(c)(c.u - X0, c.v - Y0, 0.0, c.sign, c.z)]
            for f in found:
                u, v = f.u + X0, f.v + Y0
                if all(np.hypot(u - a, v - b) > L for a, b, _ in crosses):
                    crosses.append((u, v, float(f.z)))
        return objs, crosses

    def _crops(self, g, cands):
        """small crops round the cross candidates (from the card): the full test runs on them on the CPU"""
        L = int(0.8 * self.arm_um / self.s)
        m = 5 * L + 8
        out = []
        H, W = g.shape
        for u, v, z in cands:
            X0, Y0 = max(0, int(u) - m), max(0, int(v) - m)
            X1, Y1 = min(W, int(u) + m), min(H, int(v) + m)
            out.append((X0, Y0, g[Y0:Y1, X0:X1].cpu().numpy(), z, u - X0, v - Y0))
        return out

    def _detect_from(self, core, grown, crops):
        objs = objmod.from_masks(core, grown, self.s)
        crosses = []
        L = int(0.8 * self.arm_um / self.s)
        for X0, Y0, crop, z, cu, cv in crops:
            try:
                found = find_crosses(crop, self.s, self.arm_um, self.width_um)
            except Exception:
                found = []
            pts = [(f.u + X0, f.v + Y0, float(f.z)) for f in found]
            if not pts and z >= 8.0:
                pts = [(cu + X0, cv + Y0, float(z))]
            for u, v, zz in pts:
                if all(np.hypot(u - a, v - b) > L for a, b, _ in crosses):
                    crosses.append((u, v, zz))
        return objs, crosses

    def _objects_ready(self):
        for k, fut in list(self.obj_jobs.items()):
            if fut.done():
                try:
                    objs, cr = fut.result()
                except Exception as e:
                    objs, cr = [], []
                    if not getattr(self, "_detect_err", None):
                        self._detect_err = f"{type(e).__name__}: {e}"
                        self.flags.append((k, f"objects and crosses not found: {self._detect_err}"))
                self.registry.add(k, objs)
                self.cross_seen[k] = cr
                del self.obj_jobs[k]

    def _crosses_to_graph(self):
        """every cross sighting given its node on the lattice (by its frame's current pose)"""
        g = self.graph
        c0 = np.array([(self.w - 1) / 2, (self.h - 1) / 2])
        allz = [c[2] for cs in self.cross_seen.values() for c in cs]
        # the litho's crosses are all alike: a "cross" much weaker than the strong ones is something else (a row
        # of dots, a scratch meeting an edge)
        zmin = 0.6 * float(np.percentile(allz, 90)) if allz else 0.0
        sight = [(g.index[k], np.asarray(c[:2], float)) for k, cs in self.cross_seen.items() if k in g.index
                 for c in cs if c[2] >= zmin]
        # semi-automatic: the crosses steer the frames only on the lattice the operator gave (2 crosses signed in
        # MControl: stage_to_drawing). A lattice guessed from the crosses alone can lock onto the wrong spacing or
        # numbering and pull frames aside; without the operator's lattice crosses are only objects on the map
        if not sight or self.lattice.A is None:
            g.cross = []
            return
        P = np.array([g.nodes[i].x + self.M @ (u - c0) for i, u in sight])
        # a cross is real when two frames saw it at the same place (noise and a crystal's corner do not repeat
        # there): sightings within 1 um of one another from different frames; the rest wait for a second view
        keep = np.zeros(len(P), bool)
        D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
        fr = np.array([i for i, _ in sight])
        for a_ in range(len(P)):
            if np.any((D[a_] < 1.0) & (fr != fr[a_])):
                keep[a_] = True
        if not keep.any():
            g.cross = []
            return
        # the lattice from the confirmed ones; then a cross seen by one frame only counts too when it sits on a
        # node of that lattice (within 1 um of where the fitted lattice puts the node): a false one almost never does
        self.lattice.nodes(P[keep])
        nd_all = self.lattice.nodes(P)
        if g.lat_on:
            O, ax, ay = g.lat[:2], g.lat[2], g.lat[3]
            for a_ in np.flatnonzero(~keep):
                n_, D_ = nd_all[a_]
                if n_ is None:
                    continue
                Q = O + np.array([ax * D_[0] - ay * D_[1], ay * D_[0] + ax * D_[1]])
                if np.hypot(*(P[a_] - Q)) < 1.0:
                    keep[a_] = True
        sight = [s_ for s_, k_ in zip(sight, keep) if k_]
        P = P[keep]
        nd = self.lattice.nodes(P)
        g.cross = [[i, u, D, held_out(n), n] for (i, u), (n, D) in zip(sight, nd) if n is not None]

    def resolve_objects(self, wait=False):
        if wait:
            for fut in self.obj_jobs.values():
                fut.result()
        self._objects_ready()
        before = {g.owner: tuple(np.round(g.box, 2)) for g in self.registry.groups}
        st = self.registry.resolve({n.key: n.x for n in self.graph.nodes})
        if self.canvas is not None:
            after = {g.owner: tuple(np.round(g.box, 2)) for g in self.registry.groups}
            for b in set(before.items()) ^ set(after.items()):
                self.canvas.mark_box(b[1])
        return st

    def _grey(self, key):
        """a frame's grey pixels, flat-fielded, read again from the recording (on the card in the GPU path)"""
        if self.prep is not None:
            return self._grey_t(self.frames[key])
        img = self.frames[key].image(keep=False).astype(np.float32)
        if self.flat is not None and self.flat.shape == img.shape:
            img = img / np.maximum(self.flat, 0.05)
        return img

    def _candidates(self, key, node):
        """every frame the current estimates say overlaps the new one enough, most valuable first:
        (key, kind, prior px, essential)"""
        N = len(self.graph.nodes) - 1
        if N <= 0:
            return []
        xs = np.array([n.x for n in self.graph.nodes[:N]])
        B = self.graph.B
        xn = node.s + B[:, 0] * (node.approach[0] < 0) + B[:, 1] * (node.approach[1] < 0)
        node.x = xn.copy()
        d = (xn[None, :] - xs) @ self.Minv.T                      # px, b's origin in a's pixels
        ov = np.clip(1 - np.abs(d[:, 0]) / self.w, 0, 1) * np.clip(1 - np.abs(d[:, 1]) / self.h, 0, 1)
        out = []
        row_keys = self.rows.get((node.pas, node.row), [])
        pos_in_row = {k: len(row_keys) - i for i, k in enumerate(row_keys)}      # 1 = the previous frame
        for i in np.flatnonzero(ov >= self.min_overlap):
            n = self.graph.nodes[i]
            if n.pas == node.pas and n.row == node.row:
                back = pos_in_row.get(n.key, 99)
                kind, score, ess = "row", ov[i] + (2.0 if back == 1 else 1.0 if back in (2, 4) else 0.0), back in (1, 2)
            else:
                kind = "pass" if n.pas != node.pas else "cross"
                score, ess = ov[i] + 0.5, False
            out.append([n.key, kind, d[i], ess, score])
        out.sort(key=lambda c: -c[4])
        crosses = [c for c in out if c[1] != "row"]
        for c in crosses[:2]:                                    # the best two across: essential (rows tie up)
            c[3] = True
        return [(c[0], c[1], c[2], c[3]) for c in out]

    # --- pairs
    def _pair(self, ka, kb, kind):
        na, nb = self.graph.nodes[self.graph.index[ka]], self.graph.nodes[self.graph.index[kb]]
        prior = self.Minv @ ((nb.x if nb.x is not None else nb.s) - na.x)
        # overlap the stage predicts (share of the frame)
        ov = max(0.0, 1 - abs(prior[0]) / self.w) * max(0.0, 1 - abs(prior[1]) / self.h)
        if ov < self.min_overlap:
            return None
        if hasattr(self.matcher, "match_prepared"):
            m = self.matcher.match_prepared(self.prepared[ka], self.prepared[kb], prior, self._radius(na, nb))
        else:
            m = self.matcher.match(self.images[ka], self.images[kb], prior, self._radius(na, nb))
        return ka, kb, m, kind

    def _across(self, key, node):
        """frames of other rows (and earlier passes) the stage says overlap this one enough"""
        out = []
        for (ps, row), keys in self.rows.items():
            if row == node.row and ps == node.pas:
                continue
            best = []
            for k in keys:
                n = self.graph.nodes[self.graph.index[k]]
                d = self.Minv @ (node.s - n.s)
                ov = max(0.0, 1 - abs(d[0]) / self.w) * max(0.0, 1 - abs(d[1]) / self.h)
                if ov >= self.min_overlap:
                    best.append((ov, k, "pass" if ps != node.pas else "cross"))
            best.sort(reverse=True)
            out += best[:self.cross_max]
        return out

    # --- the loop
    def add(self, frame) -> dict:
        if self.flat is None and self.flat_frames > 0:
            self.held.append(frame)
            if len(self.held) < self.flat_frames:
                return {"key": frame.id, "held": True}
            if self.prep is not None:
                import torch
                st = torch.stack([self._grey_t(f) for f in self.held])
                flat = st.median(0).values
                self.flat = (flat / flat.mean()).cpu().numpy().astype(np.float32)
                del st
            else:
                imgs = np.array([f.image().astype(np.float32) for f in self.held])
                flat = np.median(imgs, axis=0)
                self.flat = (flat / flat.mean()).astype(np.float32)
            if self.prep is not None:
                self.prep.set_flat(self.flat)
            held, self.held = self.held, []
            out = {}
            for f in held:
                out = self._add(f)
            return out
        return self._add(frame)

    def _add(self, frame) -> dict:
        m = frame.meta
        key = frame.id
        tp = time.perf_counter()
        if self.prep is not None:
            img = self._grey_t(frame)                          # on the card, flat field out
            shape = tuple(img.shape)
        else:
            img = frame.image(keep=True).astype(np.float32)
            shape = img.shape
        if shape != (self.h, self.w):
            # the frames are what they are (binning, ROI): their size wins over the session's
            self.h, self.w = shape
            self.graph.wh = (self.w, self.h)
            if self.canvas is not None and not self.canvas.frames:
                self.canvas = TiledCanvas(self.M, (self.h, self.w), self.s, load=self._colour, registry=self.registry)
                self.canvas.grey = self.draft
                self._canvas_gpu()
        self.stage_of[frame.id] = np.asarray(m["xyz_um"][:2], float)
        self.frames[key] = frame
        if m.get("retake_of") is not None:
            self.retakes.setdefault(int(m["retake_of"]), []).append(key)
        if self.prep is not None:
            bits = int(m.get("bits") or self.bits or 12)
            sat, med, top = self.prep.stats(img, bits)
            self._exposure_check(key, m, sat=sat, med=med, top=top)
            self.small[key] = self.prep.small(img)
            core, grown = self.prep.object_masks(img, self.s)
            cands = self.prep.cross_candidates(img, self.s, self.arm_um, self.width_um)
            crops = self._crops(img, cands)
            self.obj_jobs[key] = self.pool.submit(self._detect_from, core, grown, crops)
        else:
            if self.flat is not None and self.flat.shape == img.shape:
                img = img / np.maximum(self.flat, 0.05)
            self._exposure_check(key, m, img=img)
            h8, w8 = img.shape[0] // 8, img.shape[1] // 8
            self.small[key] = img[:8 * h8, :8 * w8].reshape(h8, 8, w8, 8).mean((1, 3))
            self.obj_jobs[key] = self.pool.submit(self._detect, img)
        self.t_prep += time.perf_counter() - tp
        t = m.get("t_exp_start")
        t = t / 1e9 if t is not None else time.time()
        if self.t0 is None:
            self.t0 = t
        if self.t_prev is not None and 0 < t - self.t_prev < 30:
            self.dt = (t - self.t_prev) if self.dt is None else 0.8 * self.dt + 0.2 * (t - self.t_prev)
        self.t_prev = t
        s = np.asarray(m["xyz_um"][:2], float)
        node_i = self.graph.add_node(key, s, m.get("dir", 1), m.get("row", 0), m.get("pass", 0),
                                     approach=m.get("approach"), t=t - self.t0)
        node = self.graph.nodes[node_i]
        row = self.rows.setdefault((node.pas, node.row), [])
        if self.engine:
            results = self._match_engine(key, node, img)
        else:
            results = self._match_cpu(key, node, img, row)
        row.append(key)
        best = None
        ratios = []
        for ka, kb, mt, kind in results:
            e = self.graph.add_edge(ka, kb, mt, kind)
            if e.state == "ok" and (best is None or mt.ncc > best[1].ncc):
                best = (ka, mt)
            if e.state == "ok":
                self._gain_edge(ka, kb, mt.d)
            if e.state == "ok" and not self.engine:
                ratios.append(_fine_ratio(self.prepared[ka], self.prepared[kb], mt.d))
            elif e.state == "ok" and "fine_ratio" in (mt.diag or {}):
                ratios.append(mt.diag["fine_ratio"])
        # soft (out of focus, moved): its finest detail against the same place in its neighbours. It keeps its
        # place in the graph (its position is still measured), but the panorama takes it only where nothing
        # else covers, and its region goes to the reshoot queue
        if ratios and np.median(ratios) < self.sharp_drop and key not in self.soft:
            self.soft.append(key)
            self.flags.append((key, f"soft: {np.median(ratios):.2f} of its neighbours' finest detail"))
        if best:
            node.x = self.graph.predict(key, best[0], best[1].d)
        else:
            if node.x is None:
                node.x = s.copy()
            pass                                   # judged later (a later neighbour may still tie it)
        if self.canvas is not None:
            self.canvas.set_frame(key, None, node.x, soft=key in self.soft[-1:])
        self.n += 1
        # small portions: the frames solved every few as they come (a whole solve grows with the map, so further
        # apart on a big one: about 20 solves over each stretch), and the end has only a short warm pass left
        if self.n % max(self.solve_every, self.n // 20) == 0:
            self.solve()
        if self.canvas is not None:
            tr = time.perf_counter()
            self.canvas.flush(self.preview_tiles)
            self.t_render += time.perf_counter() - tr
        if self.engine:
            frame.forget()
        return {"key": key, "pairs": len(results), "accepted": sum(r[2].ok for r in results)}

    def _match_cpu(self, key, node, img, row):
        self.images[key] = img
        self.prepared[key] = prepare(img)
        jobs = [(row[-k], key, "row") for k in self.k_back if len(row) >= k]
        jobs += [(k2, key, kind) for _, k2, kind in self._across(key, node)]
        t = time.perf_counter()
        results = [r for r in self.pool.map(lambda j: self._pair(*j), jobs) if r is not None]
        self.t_match += time.perf_counter() - t
        return results

    def _match_engine(self, key, node, img):
        t = time.perf_counter()
        self.matcher.add_frame(key, img)
        cands = self._candidates(key, node)
        essential = sum(c[3] for c in cands)
        n = self.matcher.pairs_budget(self.dt, essential)
        take = [c for c in cands if c[3]] + [c for c in cands if not c[3]][:max(0, n - essential)]
        jobs = [(c[0], key, c[1], c[2], self._radius(self.graph.nodes[self.graph.index[c[0]]], node)) for c in take]
        try:
            results = self.matcher.match_many(jobs)
        except RuntimeError as e:
            # out of memory on the card (another stitch shares it): fewer frames kept on it, the cache freed, again
            if "out of memory" not in str(e).lower():
                raise
            import torch
            self.matcher.store.shrink(0.5)
            torch.cuda.empty_cache()
            results = self.matcher.match_many(jobs)
        for tr, k, u in self.matcher.take_obs():
            self.graph.add_obs(tr, k, u)
        self.t_match += time.perf_counter() - t
        return results

    def solve(self):
        t = time.perf_counter()
        self._objects_ready()
        self._crosses_to_graph()
        st = self.graph.solve()
        # the backlash is measured once frames approached from the minus side are tied to the others by pictures
        if st and st.get("pairs_used", 0) > 0 and any(min(n.approach) < 0 for n in self.graph.nodes):
            self.b_known = True
        self.t_solve += time.perf_counter() - t
        if self.canvas is not None:
            for n in self.graph.nodes:
                if n.key in self.canvas.frames:
                    self.canvas.move(n.key, n.x, min_um=0.05 * self.s)
            self.canvas.set_gains(self._gains())
            st["objects"] = self.resolve_objects()
        return st

    def finish(self):
        if self.held:                  # fewer frames than the flat needs: without it
            held, self.held, self.flat_frames = self.held, [], 0
            for f in held:
                self._add(f)
        st = self.solve()
        for fut in self.obj_jobs.values():
            fut.result()
        st = self.solve()           # a second pass with the disowned pairs settled; every frame's objects in
        tr = time.perf_counter()
        # no frames asked for off the snake (an object cut by every frame stays cut by a seam): MControl retakes
        # only along the scan's own path, before the finish
        self.supersede()
        flagged = {k for k, _ in self.flags}
        for k in self.unheld():
            if k not in flagged:
                self.flags.append((k, "no pair accepted: placed by the stage alone"))
        if self.canvas is not None:
            self.canvas.flush()
            self.t_render += time.perf_counter() - tr
        self.pool.shutdown()
        return st
