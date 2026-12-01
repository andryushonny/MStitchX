"""The matcher the live loop calls once per frame, everything on the card.

    add_frame(key, img)      upload, band-pass, XFeat features (one pass per frame, kept)
    match_many(jobs)         all pairs of the new frame together:
        1. LighterGlue on all pairs in one batch; each pair's translation voted (largest group, and the second)
        2. phase correlation, batched: round the network's translation (a few px) where it found one, over the
           whole stage reach where it did not (the network is a finder: a pair it misses still gets measured)
        3. NCC of the candidates over the whole overlap; the best refined by batched Gauss-Newton (full overlap),
           then its four quarters (how far independent parts disagree): the measurement and its honest covariance
        4. verdict: the same rules as the classical matcher (`match.base.verdict`)
    tracks                   the network's correspondences of accepted pairs chained through time: one physical
                             point seen in many frames (x, y, t). Each observation refined to ~0.02 px against
                             the track's first patch (batched patch Gauss-Newton); the graph takes them as
                             landmarks, weighted by their measured scatter
    pairs_budget(dt)         how many pairs fit in the time between frames (dt): the card is kept busy with
                             more partners (further back along the row, other rows, earlier passes) when the
                             frames come slowly, fewer when they come fast; never fewer than the essential ones
"""
from __future__ import annotations

import time

import numpy as np

from ..match.base import Match, not_fixed, verdict
from . import budget, device, info, setup
from .measure import fine_ratio, lk, ncc_int, ncc_many, patch_lk, phase_corr, quarters, templates
from .store import FrameStore


class GpuMatcher:
    def __init__(self, neural: bool = True, mode: str = "lighterglue", dev=None, tracks: bool = True,
                 top_k: int = 1024, peaks: int = 6, power: float = 0.7, min_ncc: float = 0.3, max_spread: float = 0.5,
                 inlier_px: float = 1.5, min_inliers: int = 12, find_px: float = 4.0, patch_r: int = 10,
                 max_track_obs: int = 400, load=None, vram_share: float = 0.5):
        import torch
        self.torch = torch
        self.dev = device(dev) if not hasattr(dev, "type") else dev
        setup(self.dev)
        self.store = FrameStore(self.dev, budget(self.dev, vram_share), load=load)
        self.neural = None
        if neural:
            from .neural import Neural
            self.neural = Neural(self.dev, top_k=top_k, mode=mode)
        self.name = ("neural" if neural and mode == "lighterglue" else "neural-mnn" if neural else "pc") + f"@{self.dev.type}"
        self.peaks, self.power, self.min_ncc, self.max_spread = peaks, power, min_ncc, max_spread
        self.inlier_px, self.min_inliers, self.find_px = inlier_px, min_inliers, find_px
        self.tracks_on = bool(tracks and neural)
        self.patch_r = patch_r
        self.max_track_obs = max_track_obs
        # tracks: (frame, keypoint index) -> track; per track its template (first patch)
        self.kp_track: dict = {}
        self.track_ref: list = []            # track -> (frame key, keypoint xy)
        self.tmpl: dict = {}                 # track -> (T, gx, gy) tensors (on the device)
        self.new_obs: list = []              # [track, frame key, u (2,), state]: "ref" (the template's own point),
                                             # "pending" (to refine), "ready" (refined); not yet in the graph
        self.t_pair = 0.03                   # s per pair (running estimate)
        self.t_frame = 0.03                  # s per frame (upload, features)
        self.stats = {"pairs": 0, "found_by_network": 0, "network_missed": 0, "track_obs": 0, "tracks": 0}
        self.info = info(self.dev)
        self.profile = None                  # {step: seconds} when set to a dict (mstitchx gpu)
        self.keep_corr = False               # keep each pair's correspondences (for `mstitchx explain`)
        self.corr = {}                       # (ka, kb) -> (pa, pb, members of the voted group)

    def _tick(self, name, t):
        """with profiling on: wait for the card, add the time since t to the step, return now"""
        if self.profile is None:
            return t
        if self.dev.type == "cuda":
            self.torch.cuda.synchronize(self.dev)
        now = time.perf_counter()
        self.profile[name] = self.profile.get(name, 0.0) + now - t
        return now

    # --- frames
    def add_frame(self, key, img):
        """img: numpy, or a tensor already on the card (FramePrep)"""
        t = time.perf_counter()
        if self.torch.is_tensor(img):
            b, g = self.store.put(key, None, raw=img.to(self.dev).float())
        else:
            b, g = self.store.put(key, img)
        if self.neural is not None:
            self.neural.features(key, g)
        if self.dev.type == "cuda":
            self.torch.cuda.synchronize(self.dev)
        self.t_frame = 0.8 * self.t_frame + 0.2 * (time.perf_counter() - t)

    def pairs_budget(self, dt_s: float | None, essential: int, most: int = 48) -> int:
        """pairs that fit in the time between frames (80 % of it), at least the essential ones"""
        if not dt_s or not np.isfinite(dt_s):
            return max(essential, 8)
        n = int((0.8 * dt_s - self.t_frame) / max(self.t_pair, 1e-3))
        return int(np.clip(n, essential, most))

    # --- pairs
    def match_many(self, jobs):
        """jobs: [(ka, kb, kind, prior (2,), radius px)] -> [(ka, kb, Match, kind)]"""
        if not jobs:
            return []
        t0 = time.perf_counter()
        As = [self.store.get(j[0]) for j in jobs]
        Bs = [self.store.get(j[1]) for j in jobs]
        priors = [np.asarray(j[3], float) for j in jobs]
        found = [None] * len(jobs)
        corr = [None] * len(jobs)
        tp = self._tick("store", t0)
        if self.neural is not None:
            corr = self.neural.match([(j[0], j[1]) for j in jobs])
            tp = self._tick("LighterGlue", tp)
            from .neural import vote
            for i, c in enumerate(corr):
                if c is None:
                    continue
                pa, pb, ia, ib = c
                g = vote(pa - pb, priors[i], jobs[i][4], self.inlier_px)
                if g and g[0][0] >= self.min_inliers:
                    found[i] = g
                if self.keep_corr:
                    self.corr[(jobs[i][0], jobs[i][1])] = (pa, pb, g[0][2] if g else np.zeros(len(pa), bool))
        # phase correlation: round the network's answer, or over the whole reach
        d0s, rad = [], []
        for i, j in enumerate(jobs):
            if found[i]:
                d0s.append(np.round(found[i][0][1]))
                rad.append(self.find_px)
            else:
                d0s.append(np.round(priors[i]))
                rad.append(j[4])
        tp = self._tick("vote", tp)
        cands = phase_corr(As, Bs, d0s, rad, peaks=self.peaks, power=self.power)
        cands = [None if c is None else np.array(not_fixed(list(c), priors[i])).reshape(-1, 2) for i, c in enumerate(cands)]
        tp = self._tick("phase correlation", tp)
        best, alts, npxs = self._candidates(As, Bs, cands, found)
        tp = self._tick("NCC of candidates", tp)
        out = self._measure(jobs, As, Bs, priors, found, corr, best, alts, npxs)
        tp = self._tick("measure (LK, quarters, tracks)", tp)
        # a pair the network steered wrong (its group was consistent but the overlap does not agree): measured
        # again over the stage's whole reach, as if the network had not been asked
        retry = [k for k, r in enumerate(out) if found[k] is not None and not r[2].ok]
        if retry:
            sub = [jobs[k] for k in retry]
            nf = [None] * len(sub)
            c2 = phase_corr([As[k] for k in retry], [Bs[k] for k in retry], [np.round(priors[k]) for k in retry],
                            [jobs[k][4] for k in retry], peaks=self.peaks, power=self.power)
            c2 = [None if c is None else np.array(not_fixed(list(c), priors[retry[j]])).reshape(-1, 2) for j, c in enumerate(c2)]
            b2, a2, n2 = self._candidates([As[k] for k in retry], [Bs[k] for k in retry], c2, nf)
            o2 = self._measure(sub, [As[k] for k in retry], [Bs[k] for k in retry], [priors[k] for k in retry], nf,
                               [None] * len(sub), b2, a2, n2, chain=False)
            for j, k in enumerate(retry):
                if o2[j][2].ok:
                    o2[j][2].diag["network"] = "steered wrong: measured over the stage's reach"
                    out[k] = o2[j]
                    self.stats["network_missed"] += 1
                    self.stats["found_by_network"] -= 1
        tp = self._tick("retry", tp)
        if self.tracks_on and jobs:
            self._refine_new(jobs[0][1])
        tp = self._tick("track patches", tp)
        if self.dev.type == "cuda":
            self.torch.cuda.synchronize(self.dev)
        dt = time.perf_counter() - t0
        self.t_pair = 0.8 * self.t_pair + 0.2 * dt / len(jobs)
        return out

    def _candidates(self, As, Bs, cands, found):
        best, alts, npxs = [], [], []
        for i in range(len(As)):
            cs = cands[i]
            if cs is None or not len(cs):
                best.append(None)
                alts.append((0.0, None))
                npxs.append(0)
                continue
            sc = sorted(((*ncc_int(As[i], Bs[i], c), c) for c in cs), key=lambda s: -s[0])
            n1, npx, d1 = sc[0]
            alt = next(((n, d) for n, _, d in sc[1:] if np.hypot(*(d - d1)) > 2.0), (0.0, None))
            # the network's second group (a period away) is a candidate too
            if found[i] and len(found[i]) > 1:
                d2 = np.round(found[i][1][1])
                if np.hypot(*(d2 - d1)) > 2.0:
                    n2 = ncc_int(As[i], Bs[i], d2)[0]
                    if n2 > alt[0]:
                        alt = (n2, d2)
            best.append(np.asarray(d1, float))
            alts.append(alt)
            npxs.append(npx)
        return best, alts, npxs

    def _measure(self, jobs, As, Bs, priors, found, corr, best, alts, npxs, chain=True):
        """the refinement, quarters and verdict of every pair with a candidate; in job order"""
        res = [None] * len(jobs)
        idx = [i for i in range(len(jobs)) if best[i] is not None]
        if idx:
            t1 = time.perf_counter()
            d, cov, rms, used = lk([As[i] for i in idx], [Bs[i] for i in idx], [best[i] for i in idx])
            t1 = self._tick("  LK", t1)
            for k, i in enumerate(idx):
                if not np.all(np.isfinite(d[k])) or np.hypot(*(d[k] - best[i])) > 1.5:
                    d[k], cov[k] = best[i], np.eye(2) * 0.25
            nref = ncc_many([As[i] for i in idx], [Bs[i] for i in idx], list(d))
            t1 = self._tick("  NCC at d", t1)
            spread = quarters([As[i] for i in idx], [Bs[i] for i in idx], list(d))
            t1 = self._tick("  quarters", t1)
            for k, i in enumerate(idx):
                diag = {"rms": float(rms[k]), "pixels": int(used[k])}
                if found[i]:
                    diag.update({"network_inliers": found[i][0][0], "network_d": np.round(found[i][0][1], 3).tolist(),
                                 "matches": int(len(corr[i][0]))})
                elif self.neural is not None:
                    diag["network"] = "missed: phase correlation over the stage's reach"
                m = verdict(self.name, d[k], cov[k], nref[k][0], spread[k], alts[k][0], alts[k][1], npxs[i],
                            self.min_ncc, self.max_spread, diag)
                if m.ok:
                    m.diag["fine_ratio"] = fine_ratio(As[i], Bs[i], d[k])
                res[i] = (jobs[i][0], jobs[i][1], m, jobs[i][2])
                if chain:
                    self.stats["pairs"] += 1
                    if self.neural is not None:
                        self.stats["found_by_network" if found[i] else "network_missed"] += 1
                if m.ok and found[i] and self.tracks_on and chain:
                    self._chain(jobs[i][0], jobs[i][1], corr[i], found[i][0][2], d[k])
        for i in range(len(jobs)):
            if res[i] is None:
                res[i] = (jobs[i][0], jobs[i][1], Match(priors[i], np.eye(2) * 1e6, -1, False, method=self.name,
                                                        why="no overlap or no peak"), jobs[i][2])
        return res

    # --- tracks: (x, y, t)
    def _chain(self, ka, kb, corr, members, d):
        """correspondences of an accepted pair that agree with its measured d: kb's keypoints join ka's tracks"""
        pa, pb, ia, ib = corr
        t = pa - pb
        keep = members & (np.hypot(*(t - d).T) <= self.inlier_px)
        sel = np.flatnonzero(keep)
        if len(sel) > self.max_track_obs:
            # spread over the overlap: every k-th by position order
            sel = sel[np.argsort(pb[sel, 0] * 7919 + pb[sel, 1])][:: max(1, len(sel) // self.max_track_obs)]
        new_tracks = []
        for s in sel:
            a, b = (ka, int(ia[s])), (kb, int(ib[s]))
            if b in self.kp_track:
                continue
            tr = self.kp_track.get(a)
            if tr is None:
                tr = len(self.track_ref)
                # the template on whole pixels: its samples are the frame's own (not interpolated, not smoothed)
                ref = np.round(pa[s])
                self.track_ref.append((ka, ref))
                self.kp_track[a] = tr
                self.new_obs.append([tr, ka, ref.copy(), "ref"])
                new_tracks.append(tr)
            self.kp_track[b] = tr
            # start where the measured d puts the template's point (the keypoint itself is good to ~0.5 px)
            self.new_obs.append([tr, kb, self.track_ref[tr][1] - d if self.track_ref[tr][0] == ka else pb[s].copy(), "pending"])
        if new_tracks:
            A = self.store.get(ka)
            pts = np.array([self.track_ref[t][1] for t in new_tracks])
            T, gx, gy, ok = templates(A, pts, self.patch_r)
            for k, tr in enumerate(new_tracks):
                if bool(ok[k]):
                    self.tmpl[tr] = (T[k], gx[k], gy[k])
        self.stats["tracks"] = len(self.track_ref)

    def _refine_new(self, kb):
        """the new frame's observations, each refined against its track's template, all at once; an observation
        that does not refine (patch off the frame, weak, moved more than 2 px) is dropped"""
        todo = [o for o in self.new_obs if o[1] == kb and o[3] == "pending" and o[0] in self.tmpl]
        if todo:
            torch = self.torch
            T = torch.stack([self.tmpl[o[0]][0] for o in todo])
            gx = torch.stack([self.tmpl[o[0]][1] for o in todo])
            gy = torch.stack([self.tmpl[o[0]][2] for o in todo])
            p0 = np.array([o[2] for o in todo])
            p, ncc, ok = patch_lk(self.store.get(kb), T, gx, gy, p0, self.patch_r)
            for k, o in enumerate(todo):
                if ok[k] and ncc[k] >= 0.8 and np.hypot(*(p[k] - p0[k])) <= 2.0:
                    o[2], o[3] = p[k], "ready"
        self.new_obs = [o for o in self.new_obs if not (o[1] == kb and o[3] == "pending")]

    def take_obs(self):
        """observations ready for the graph: (track, frame key, u px)"""
        ready = [o for o in self.new_obs if o[3] in ("ref", "ready")]
        self.new_obs = [o for o in self.new_obs if o[3] == "pending"]
        self.stats["track_obs"] += len(ready)
        return [(o[0], o[1], np.asarray(o[2], float)) for o in ready]
