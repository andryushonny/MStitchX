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

from .canvas import TiledCanvas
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
                 solve_every: int = 20, threads: int = 4, preview_tiles: int = 8, sharp_drop: float = 0.6,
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
        self.canvas = TiledCanvas(self.M, (self.h, self.w), self.s) if canvas else None
        if self.engine and getattr(matcher, "store", None) is not None:
            matcher.store.load = self._grey
        self.prepared = {}             # key -> band-passed image (for the classical matcher)
        self.images = {}
        self.rows: dict = {}           # (pass, row) -> [keys in arrival order]
        self.sharp = deque(maxlen=50)
        self.sharp_drop = sharp_drop
        self.soft: list = []
        self.flags: list = []          # (key, reason): to the reshoot queue
        self.n = 0
        self.t_match = 0.0
        self.t_solve = 0.0
        self.fov = np.abs(self.M) @ np.array([self.w, self.h])
        # the optics' own pattern (vignetting, dust on the optics: the same pixel in every frame) out, before
        # anything is matched: else it is in both frames of a pair and pulls their match towards no shift.
        # The first flat_frames frames (the sample moves under them) give it; the live loop starts after them.
        self.flat = None
        self.flat_frames = flat_frames
        self.stage_of = {}
        self.held = []

    def _radius(self, na, nb):
        if self.b_known or not (min(na.approach) < 0 or min(nb.approach) < 0):
            return self.radius_px
        return self.radius_px + self.radius_bl

    def _grey(self, key):
        """a frame's grey pixels, flat-fielded, read again from the recording"""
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
            imgs = np.array([f.image().astype(np.float32) for f in self.held])
            flat = np.median(imgs, axis=0)
            self.flat = (flat / flat.mean()).astype(np.float32)
            held, self.held = self.held, []
            out = {}
            for f in held:
                out = self._add(f)
            return out
        return self._add(frame)

    def _add(self, frame) -> dict:
        img = frame.image(keep=not self.engine).astype(np.float32)
        if img.shape != (self.h, self.w):
            # the frames are what they are (binning, ROI): their size wins over the session's
            self.h, self.w = img.shape
            self.graph.wh = (self.w, self.h)
            if self.canvas is not None and not self.canvas.frames:
                self.canvas = TiledCanvas(self.M, (self.h, self.w), self.s)
        self.stage_of[frame.id] = np.asarray(frame.meta["xyz_um"][:2], float)
        if self.flat is not None and self.flat.shape == img.shape:
            img = img / np.maximum(self.flat, 0.05)
        m = frame.meta
        key = frame.id
        self.frames[key] = frame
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
            if e.state == "ok" and not self.engine:
                ratios.append(_fine_ratio(self.prepared[ka], self.prepared[kb], mt.d))
        # soft (out of focus, moved): its finest detail against the same place in its neighbours. It keeps its
        # place in the graph (its position is still measured), but the panorama takes it only where nothing
        # else covers, and its region goes to the reshoot queue
        if ratios and np.median(ratios) < self.sharp_drop:
            self.soft.append(key)
            self.flags.append((key, f"soft: {np.median(ratios):.2f} of its neighbours' finest detail"))
        if best:
            node.x = self.graph.predict(key, best[0], best[1].d)
        else:
            if node.x is None:
                node.x = s.copy()
            self.flags.append((key, "no pair accepted: placed by the stage alone"))
        if self.canvas is not None:
            self.canvas.set_frame(key, img, node.x, soft=key in self.soft[-1:])
        self.n += 1
        if self.n % self.solve_every == 0:
            self.solve()
        if self.canvas is not None:
            self.canvas.flush(self.preview_tiles)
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
        results = self.matcher.match_many(jobs)
        for tr, k, u in self.matcher.take_obs():
            self.graph.add_obs(tr, k, u)
        self.t_match += time.perf_counter() - t
        return results

    def solve(self):
        t = time.perf_counter()
        st = self.graph.solve()
        # the backlash is measured once frames approached from the minus side are tied to the others by pictures
        if st and st.get("pairs_used", 0) > 0 and any(min(n.approach) < 0 for n in self.graph.nodes):
            self.b_known = True
        self.t_solve += time.perf_counter() - t
        if self.canvas is not None:
            for n in self.graph.nodes:
                if n.key in self.canvas.frames:
                    self.canvas.move(n.key, n.x, min_um=0.05 * self.s)
        return st

    def finish(self):
        if self.held:                  # fewer frames than the flat needs: without it
            held, self.held, self.flat_frames = self.held, [], 0
            for f in held:
                self._add(f)
        st = self.solve()
        st = self.solve()           # a second pass with the disowned pairs settled
        if self.canvas is not None:
            self.canvas.flush()
        self.pool.shutdown()
        return st
