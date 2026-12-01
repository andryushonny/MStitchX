"""The XY pose graph: where every frame's centre really is (stage um), from the pictures and the stage.

Unknowns: x_k (2 per frame); the backlash, per axis: bx (2) for frames whose X was approached from the minus
side, by (2) for Y approached from minus (the plus side is the frame of reference; a backlash shifts a frame in
both x and y a little, so each is a 2-vector); landmarks L_t (2 per keypoint track: one physical point seen in
several frames over time). Measurements:

    pair a -> b found at d (px, cov C):   x_b - x_a = M d                    weight (M C M^T)^-1, Cauchy
    the stage said s_k:                   x_k - s_k - [ax<0] bx - [ay<0] by   weight 1 / sigma_stage^2
    track t seen in frame k at u (px):    x_k + M (u - c) = L_t               weight 1 / sigma_track^2, Cauchy;
                                                                             sigma_track measured from the
                                                                             tracks' own scatter, every solve
    a point known to be at P:             x_k + M (u - c) = P                 control points, crosses
    the backlash itself:                  bx, by ~ 0 +- sigma_backlash        (keeps an axis never run backwards
                                                                             determined)

M (px -> um) is the fixed calibration, c the frame centre. Solved by conjugate gradients on the normal equations
(sparse: a frame touches only its neighbours and its tracks), iteratively reweighted, warm-started; on the card
when one is given (float64 there too). A pair the rest disowns (5 sigma) is rejected and reported; islands
(frames joined to the rest by no accepted pair or track) are reported.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Edge:
    a: int
    b: int
    d: np.ndarray          # px
    cov: np.ndarray        # px^2
    kind: str              # "row" (along the row), "cross" (between rows), "pass" (an earlier pass), "bridge"
    ncc: float = 0.0
    method: str = ""
    state: str = "ok"      # ok | rejected | doubtful (ambiguous: kept out of the solve until settled)
    alt_d: np.ndarray | None = None
    resid_px: float = np.nan
    why: str = ""
    diag: dict | None = None
    cov_scale: float = 1.0     # from the cycles: how much worse than its formal covariance this kind measures


@dataclass
class Node:
    key: int               # frame id
    s: np.ndarray          # stage reading of its centre (um)
    dir: int               # +1 X+, -1 X- (the row's direction)
    row: int
    pas: int = 0
    x: np.ndarray | None = None
    approach: tuple = (1, 1)   # the side each axis was last approached from (+1 / -1)
    t: float = 0.0             # when it was taken (s from the first frame): the third axis


class PoseGraph:
    def __init__(self, M: np.ndarray, sigma_stage_um: float = 1.0, cauchy: float = 3.0, backlash: bool = True,
                 sigma_backlash_um: float = 10.0, frame_size=(0, 0), dev=None):
        self.M = np.asarray(M, float)
        self.Minv = np.linalg.inv(self.M)
        self.sig_s = float(sigma_stage_um)
        self.sig_b = float(sigma_backlash_um)
        self.c = float(cauchy)
        self.nodes: list[Node] = []
        self.index: dict[int, int] = {}
        self.edges: list[Edge] = []
        self.anchors: list = []        # (node, u px offset from centre, P um, sigma um)
        self.B = np.zeros((2, 2))      # columns: bx, by
        self.fit_backlash = backlash
        self.wh = frame_size           # (w, h): the centre c = ((w-1)/2, (h-1)/2)
        self.obs_t: list = []          # track observations: track id, node, u (px)
        self.obs_k: list = []
        self.obs_u: list = []
        self.L: dict = {}              # track -> landmark (um), warm start
        self.sig_t_um = None           # measured scatter of track observations
        self.dev = dev
        self.stats: dict = {}
        # crosses on their lattice: sightings (node index, u px, Dq um, held out, (i, j)); the lattice P = O + S Dq
        self.cross: list = []
        self.lat = np.array([0.0, 0.0, 1.0, 0.0])    # Ox, Oy, ax, ay (S = [[ax, -ay], [ay, ax]])
        self.lat_on = False
        self.sig_c = None
        self.design_scale = None

    @property
    def b(self):
        """the X backlash (frames approached X-): as before"""
        return self.B[:, 0]

    # --- building
    def add_node(self, key, s, dir=1, row=0, pas=0, x0=None, approach=None, t=0.0) -> int:
        ap = tuple(int(np.sign(v)) or 1 for v in (approach if approach is not None else (dir, 1)))[:2]
        n = Node(key, np.asarray(s, float), int(dir), int(row), int(pas), approach=ap, t=float(t))
        n.x = np.asarray(x0 if x0 is not None else s, float).copy()
        self.index[key] = len(self.nodes)
        self.nodes.append(n)
        return self.index[key]

    def add_edge(self, ka, kb, match, kind) -> Edge:
        e = Edge(self.index[ka], self.index[kb], np.asarray(match.d, float), np.asarray(match.cov, float), kind,
                 match.ncc, match.method, "ok" if match.ok else "rejected", match.alt_d, why=match.why,
                 diag=dict(match.diag or {}))
        if match.ok and match.ambiguous:
            e.state = "doubtful"
        self.edges.append(e)
        return e

    def add_obs(self, track, key, u):
        if key not in self.index:
            return
        self.obs_t.append(int(track))
        self.obs_k.append(self.index[key])
        self.obs_u.append(np.asarray(u, float))

    def predict(self, key_new, ka, d) -> np.ndarray:
        """where a new frame is, from one accepted pair (for the preview, before the next solve)"""
        return self.nodes[self.index[ka]].x + self.M @ np.asarray(d, float)

    def _centre(self):
        w, h = self.wh
        return np.array([(w - 1) / 2, (h - 1) / 2])

    # --- solving
    def solve(self, iters: int = 8, _depth: int = 0):
        N = len(self.nodes)
        if N == 0:
            return {}
        nb = 2 * N
        for e in self.edges:
            if e.state == "rejected" and e.why.startswith("disowned"):
                e.state = "ok"
        use = [e for e in self.edges if e.state == "ok"]
        E = len(use)
        # pairs, whitened: L with L^T L = (M C M^T)^-1
        if E:
            if _depth == 0:
                self.cycles = self.cycle_check(use)
            C = np.einsum("ij,ejk,lk->eil", self.M, np.array([e.cov * e.cov_scale for e in use]), self.M) + np.eye(2) * 1e-8
            Lw = np.linalg.cholesky(np.linalg.inv(C)).transpose(0, 2, 1)
            md = np.einsum("ij,ej->ei", self.M, np.array([e.d for e in use]))
            ea = np.array([e.a for e in use], int)
            eb = np.array([e.b for e in use], int)
        else:
            Lw, md, ea, eb = np.zeros((0, 2, 2)), np.zeros((0, 2)), np.zeros(0, int), np.zeros(0, int)
        # tracks with two observations or more
        tid = np.array(self.obs_t, int)
        ok_tracks = {}
        if len(tid):
            u_, cnt = np.unique(tid, return_counts=True)
            for t_, c_ in zip(u_, cnt):
                if c_ >= 2:
                    ok_tracks[int(t_)] = len(ok_tracks)
        osel = np.array([t in ok_tracks for t in self.obs_t], bool) if len(tid) else np.zeros(0, bool)
        ot = np.array([ok_tracks[t] for t in tid[osel]], int) if osel.any() else np.zeros(0, int)
        ok_ = np.array(self.obs_k, int)[osel] if osel.any() else np.zeros(0, int)
        Mu = (np.array(self.obs_u)[osel] - self._centre()) @ self.M.T if osel.any() else np.zeros((0, 2))
        T = len(ok_tracks)
        nlat = nb + 4
        nl = nb + 8
        nun = nl + 2 * T
        x = np.zeros(nun)
        x[:nb] = np.concatenate([n.x for n in self.nodes])
        x[nb:nlat] = self.B.T.reshape(-1)        # bx (2), by (2)
        # crosses: the fitted ones (not held out) on nodes seen at least once
        cf = [c for c in self.cross if not c[3]]
        self.lat_on = len({c[4] for c in cf}) >= 2
        if cf:
            ck = np.array([c[0] for c in cf], int)
            cMu = np.array([c[1] for c in cf]) @ self.M.T - self._centre() @ self.M.T
            cD = np.array([c[2] for c in cf])
        else:
            ck, cMu, cD = np.zeros(0, int), np.zeros((0, 2)), np.zeros((0, 2))
        if self.lat_on and not np.any(self.lat[:2]):
            # warm start: the lattice through the crosses where the frames are now (linear least squares)
            P = np.stack([x[2 * ck], x[2 * ck + 1]], 1) + cMu
            Aq = np.zeros((2 * len(ck), 4))
            Aq[0::2] = np.stack([np.ones(len(ck)), np.zeros(len(ck)), cD[:, 0], -cD[:, 1]], 1)
            Aq[1::2] = np.stack([np.zeros(len(ck)), np.ones(len(ck)), cD[:, 1], cD[:, 0]], 1)
            self.lat = np.linalg.lstsq(Aq, P.reshape(-1), rcond=None)[0]
        x[nlat:nl] = self.lat
        sig_c = self.sig_c or 0.05
        inv_tr = {v: k for k, v in ok_tracks.items()}
        if T:
            # landmarks: warm start, else the mean of their observations
            P = x[2 * ok_ + 0], x[2 * ok_ + 1]
            pts = np.stack(P, 1) + Mu
            s = np.zeros((T, 2))
            np.add.at(s, ot, pts)
            m = s / np.bincount(ot, minlength=T)[:, None]
            for j in range(T):
                m[j] = self.L.get(inv_tr[j], m[j])
            x[nl:] = m.reshape(-1)
        sig_t = self.sig_t_um or 0.1 * float(np.sqrt(abs(np.linalg.det(self.M))))
        ap = np.array([n.approach for n in self.nodes], int)
        negx, negy = (ap[:, 0] < 0).astype(float), (ap[:, 1] < 0).astype(float)
        sk = np.array([n.s for n in self.nodes])
        w_e = np.ones(E)
        w_o = np.ones(len(ot))
        w_c = np.ones(len(ck))
        z = np.zeros(E)
        rows_I, rows_C, rows_R = [], [], []

        def block(I, Cf, R):
            rows_I.append(np.asarray(I, np.int64))
            rows_C.append(np.asarray(Cf, float))
            rows_R.append(np.asarray(R, float))

        for it in range(iters):
            rows_I.clear(), rows_C.clear(), rows_R.clear()
            W = []
            for r in range(2):
                # pairs: L[r] . (x_b - x_a - md)
                if E:
                    block(np.stack([2 * eb, 2 * eb + 1, 2 * ea, 2 * ea + 1], 1),
                          np.stack([Lw[:, r, 0], Lw[:, r, 1], -Lw[:, r, 0], -Lw[:, r, 1]], 1),
                          np.einsum("ej,ej->e", Lw[:, r], md))
                    W.append(w_e)
                # stage priors: (x_k - s_k - negx bx - negy by) / sigma
                bl = 1.0 if self.fit_backlash else 0.0
                k = np.arange(N)
                block(np.stack([2 * k + r, np.full(N, nb + r), np.full(N, nb + 2 + r), np.zeros(N, int)], 1),
                      np.stack([np.full(N, 1.0), -bl * negx, -bl * negy, np.zeros(N)], 1) / self.sig_s,
                      sk[:, r] / self.sig_s)
                W.append(np.ones(N))
                # tracks: (x_k + Mu - L_t) / sigma_t
                if len(ot):
                    block(np.stack([2 * ok_ + r, nl + 2 * ot + r, np.zeros(len(ot), int), np.zeros(len(ot), int)], 1),
                          np.stack([np.full(len(ot), 1.0), np.full(len(ot), -1.0), np.zeros(len(ot)), np.zeros(len(ot))], 1) / sig_t,
                          -Mu[:, r] / sig_t)
                    W.append(w_o)
            # crosses on the lattice: x_k + Mu - O - S Dq = 0
            if self.lat_on:
                n_ = len(ck)
                block(np.stack([2 * ck, np.full(n_, nlat), np.full(n_, nlat + 2), np.full(n_, nlat + 3)], 1),
                      np.stack([np.ones(n_), -np.ones(n_), -cD[:, 0], cD[:, 1]], 1) / sig_c, -cMu[:, 0] / sig_c)
                W.append(w_c)
                block(np.stack([2 * ck + 1, np.full(n_, nlat + 1), np.full(n_, nlat + 2), np.full(n_, nlat + 3)], 1),
                      np.stack([np.ones(n_), -np.ones(n_), -cD[:, 1], -cD[:, 0]], 1) / sig_c, -cMu[:, 1] / sig_c)
                W.append(w_c)
            # the lattice weakly (keeps it determined with no crosses)
            block(np.array([[nlat, 0, 0, 0], [nlat + 1, 0, 0, 0], [nlat + 2, 0, 0, 0], [nlat + 3, 0, 0, 0]]),
                  np.array([[1e-6, 0, 0, 0], [1e-6, 0, 0, 0], [1.0, 0, 0, 0], [1.0, 0, 0, 0]]),
                  np.array([1e-6 * self.lat[0], 1e-6 * self.lat[1], 1.0, 0.0]))
            W.append(np.ones(4))
            # the backlash ~ 0 (weakly); anchors
            block(np.array([[nb + j, 0, 0, 0] for j in range(4)]), np.array([[1.0 / self.sig_b, 0, 0, 0]] * 4), np.zeros(4))
            W.append(np.ones(4))
            for (kk, u, Pp, sg) in self.anchors:
                off = self.M @ np.asarray(u, float)
                block(np.array([[2 * kk, 0, 0, 0], [2 * kk + 1, 0, 0, 0]]), np.array([[1.0 / sg, 0, 0, 0]] * 2),
                      (np.asarray(Pp, float) - off) / sg)
                W.append(np.ones(2))
            I = np.concatenate(rows_I)
            Cf = np.concatenate(rows_C)
            Rh = np.concatenate(rows_R)
            Wt = np.concatenate(W)
            x = solve_rows(I, Cf, Wt, Rh, nun, x, self.dev)
            changed = False
            if E:
                res = np.stack([x[2 * eb], x[2 * eb + 1]], 1) - np.stack([x[2 * ea], x[2 * ea + 1]], 1) - md
                z = np.linalg.norm(np.einsum("kij,kj->ki", Lw, res), axis=1)
                w_new = 1.0 / (1.0 + (z / self.c) ** 2)
                changed |= np.max(np.abs(w_new - w_e)) > 1e-3
                w_e = w_new
            if len(ot):
                ro = np.stack([x[2 * ok_], x[2 * ok_ + 1]], 1) + Mu - np.stack([x[nl + 2 * ot], x[nl + 2 * ot + 1]], 1)
                rn = np.linalg.norm(ro, axis=1)
                nbar = len(ot) / max(T, 1)
                sig_new = max(np.median(rn) / 1.1774 * np.sqrt(nbar / max(nbar - 1, 1e-3)),
                              0.005 * float(np.sqrt(abs(np.linalg.det(self.M)))))
                changed |= abs(sig_new - sig_t) > 0.05 * sig_t
                sig_t = sig_new
                w_new = 1.0 / (1.0 + (rn / sig_t / self.c) ** 2)
                changed |= np.max(np.abs(w_new - w_o)) > 1e-3
                w_o = w_new
            if self.lat_on:
                L_ = x[nlat:nl]
                Pq = np.stack([L_[0] + L_[2] * cD[:, 0] - L_[3] * cD[:, 1], L_[1] + L_[3] * cD[:, 0] + L_[2] * cD[:, 1]], 1)
                rc = np.hypot(*(np.stack([x[2 * ck], x[2 * ck + 1]], 1) + cMu - Pq).T)
                sc_new = max(float(np.median(rc)) / 1.1774, 0.01)
                changed |= abs(sc_new - sig_c) > 0.05 * sig_c
                sig_c = sc_new
                wc_new = 1.0 / (1.0 + (rc / sig_c / self.c) ** 2)
                changed |= np.max(np.abs(wc_new - w_c)) > 1e-3
                w_c = wc_new
            if not changed:
                break
        for k, n in enumerate(self.nodes):
            n.x = x[2 * k:2 * k + 2].copy()
        self.B = x[nb:nlat].reshape(2, 2).T.copy() if self.fit_backlash else np.zeros((2, 2))
        if self.lat_on:
            self.lat = x[nlat:nl].copy()
            self.sig_c = sig_c
            # a lattice the crosses do not fit (wrong crosses, wrong numbering) is not a ruler: left out, and
            # said so, rather than pulling the frames
            if sig_c > 0.3 and _depth < 3:
                self.cross = []
                self.lat_on = False
                self.lat = np.array([0.0, 0.0, 1.0, 0.0])
                self.lattice_rejected = f"the crosses do not fit one lattice (scatter {sig_c:.2f} um): not used"
                return self.solve(iters, _depth + 1)
        if T:
            Lm = x[nl:].reshape(T, 2)
            for j in range(T):
                self.L[inv_tr[j]] = Lm[j].copy()
            self.sig_t_um = sig_t
        rej = 0
        for k, e in enumerate(use):
            r = self.Minv @ (self.nodes[e.b].x - self.nodes[e.a].x) - e.d
            e.resid_px = float(np.hypot(*r))
            if z[k] > 5.0:
                e.state, e.why = "rejected", f"disowned by the rest ({z[k]:.1f} sigma)"
                rej += 1
        for e in self.edges:
            if e.state != "doubtful" or e.alt_d is None:
                continue
            got = self.Minv @ (self.nodes[e.b].x - self.nodes[e.a].x)
            d1, d2 = np.hypot(*(got - e.d)), np.hypot(*(got - e.alt_d))
            if d2 < d1 and d1 > 3 * max(0.2, d2):
                e.d, e.alt_d, e.state, e.why = e.alt_d.copy(), e.d.copy(), "ok", "settled by its neighbours (the other candidate)"
            elif d1 < d2 and d2 > 3 * max(0.2, d1):
                e.state, e.why = "ok", "settled by its neighbours"
        # frames the pictures put far from where the stage says, held by one or two pairs only: a pair matched on
        # the wrong period of a repeated structure (or on noise) carries the frame with it, and nothing contradicts
        # it. The stage's own scatter is measured from all frames (robustly); a frame more than 6 of it (and 1 um)
        # away, resting on <= 2 pairs, loses them (it then hangs on the stage, flagged, until something better)
        dev = np.array([n.x - n.s - self.B[:, 0] * (n.approach[0] < 0) - self.B[:, 1] * (n.approach[1] < 0) for n in self.nodes])
        dn = np.hypot(*dev.T)
        sig_hat = max(float(np.median(dn)) / 1.1774, 0.1)
        lim = max(6 * sig_hat, 1.0)
        deg = np.zeros(N, int)
        for e in self.edges:
            if e.state == "ok":
                deg[e.a] += 1
                deg[e.b] += 1
        for c in self.cross:
            if not c[3]:
                deg[c[0]] += 1
        cut = 0
        if _depth < 3:
            for k in np.flatnonzero((dn > lim) & (deg <= 2) & (deg > 0)):
                for e in self.edges:
                    if e.state == "ok" and k in (e.a, e.b):
                        e.state = "rejected"
                        e.why = f"stage: frame {self.nodes[k].key} would sit {dn[k]:.2f} um from where the stage put it (its scatter {sig_hat:.2f} um)"
                        cut += 1
            if cut:
                return self.solve(iters, _depth + 1)
        s_px = float(np.sqrt(abs(np.linalg.det(self.M))))
        self.stats = {"frames": N, "pairs": len(self.edges), "pairs_used": E - rej, "rejected": rej,
                      "doubtful": sum(e.state == "doubtful" for e in self.edges),
                      "backlash_um": self.B[:, 0].round(4).tolist(),
                      "backlash_um_by_axis": {"x": self.B[:, 0].round(4).tolist(), "y": self.B[:, 1].round(4).tolist()},
                      "stage_scatter_um": round(sig_hat, 4),
                      "cycles": getattr(self, "cycles", {}),
                      "pairs_by_method": self.method_counts(),
                      "crosses": self.cross_stats(),
                      "rejected_by_stage": sum(e.why.startswith("stage:") for e in self.edges),
                      "tracks": T, "track_obs": int(len(ot)),
                      "track_sigma_px": round(sig_t / s_px, 4) if T else None,
                      "track_frames_mean": round(len(ot) / T, 2) if T else None,
                      "islands": self.islands()}
        return self.stats

    def cycle_check(self, use):
        """The self-check without a truth: around every triangle of accepted pairs (a -> b -> c -> a) the shifts
        must add to zero. How far they miss, against what their covariances predict (z^2 ~ chi^2 with 2
        degrees of freedom, median 1.386), says how good each kind of pair really is in this scan: the
        covariances of that kind are scaled by it (never below 1) before the solve."""
        D = {}
        for e in use:
            D[(e.a, e.b)] = (e.d, e.cov, e)
        adj = {}
        for (a, b) in D:
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)

        def get(a, b):
            if (a, b) in D:
                d, c, e = D[(a, b)]
                return d, c, e
            d, c, e = D[(b, a)]
            return -d, c, e
        z2 = {}
        for a in adj:
            for b in adj[a]:
                if b <= a:
                    continue
                for c in adj[a] & adj[b]:
                    if c <= b:
                        continue
                    dab, cab, eab = get(a, b)
                    dbc, cbc, ebc = get(b, c)
                    dac, cac, eac = get(a, c)
                    clo = dab + dbc - dac
                    C = cab + cbc + cac
                    try:
                        zz = float(clo @ np.linalg.solve(C, clo))
                    except np.linalg.LinAlgError:
                        continue
                    kinds = {eab.kind, ebc.kind, eac.kind}
                    key = "row" if kinds == {"row"} else "across"
                    z2.setdefault(key, []).append((zz, (eab, ebc, eac), float(np.hypot(*clo))))
        out, fk = {}, {}
        for key, v in z2.items():
            zs = np.array([t[0] for t in v])
            fk[key] = max(float(np.median(zs) / 1.386), 1.0) if len(zs) >= 5 else 1.0
            out[key] = {"triangles": len(v), "closure_px_median": round(float(np.median([t[2] for t in v])), 4),
                        "closure_px_p95": round(float(np.percentile([t[2] for t in v], 95)), 4),
                        "sigma_scale": round(float(np.sqrt(fk[key])), 3)}
        for e in use:
            e.cov_scale = fk.get("row" if e.kind == "row" else "across", fk.get("row", 1.0))
        return out

    def cross_residuals(self):
        """every sighting's distance (um) from its node on the fitted lattice: (held out?, node, residual 2-vector)"""
        if not self.cross:
            return []
        O, ax, ay = self.lat[:2], self.lat[2], self.lat[3]
        c0 = self._centre()
        out = []
        for k, u, D, held, node in self.cross:
            P = self.nodes[k].x + self.M @ (np.asarray(u) - c0)
            Q = O + np.array([ax * D[0] - ay * D[1], ay * D[0] + ax * D[1]])
            out.append((held, node, P - Q))
        return out

    def method_counts(self):
        """accepted pairs: the network and the phase correlation agreeing (confirmed), the phase correlation
        alone (the network found nothing, or was steered wrong), the classical matcher (no network asked)"""
        c = {"confirmed": 0, "phase_correlation_only": 0, "no_network": 0}
        for e in self.edges:
            if e.state != "ok":
                continue
            dg = e.diag or {}
            if "network_inliers" in dg and "network" not in dg:
                c["confirmed"] += 1
            elif "network" in dg:
                c["phase_correlation_only"] += 1
            else:
                c["no_network"] += 1
        return c

    def cross_stats(self):
        r = self.cross_residuals()
        if not r or not self.lat_on:
            return {"sightings": len(self.cross), "lattice": False, "why": getattr(self, "lattice_rejected", None)}
        q = lambda v: {"median": round(float(np.median(v)), 4), "p95": round(float(np.percentile(v, 95)), 4),
                       "max": round(float(np.max(v)), 4), "n": int(len(v))} if len(v) else None
        held = [np.hypot(*e) for h, _, e in r if h]
        fit = [np.hypot(*e) for h, _, e in r if not h]
        # a node's sightings in different frames: how far apart they put the same cross (seam consistency)
        by = {}
        for h, n, e in r:
            by.setdefault(n, []).append(e)
        spread = [float(np.max(np.hypot(*(np.array(v) - np.mean(v, 0)).T))) for v in by.values() if len(v) > 1]
        scale = float(np.hypot(self.lat[2], self.lat[3]))
        ppm = (scale * self.design_scale - 1) * 1e6 if self.design_scale else None
        return {"lattice": True, "nodes": len(by), "sightings": len(r), "held_out_um": q(held), "fitted_um": q(fit),
                "same_cross_in_frames_um": q(spread),
                "turn_deg": round(float(np.degrees(np.arctan2(self.lat[3], self.lat[2]))), 4),
                "scale_ppm_vs_drawing": None if ppm is None else round(ppm, 1),
                "misplaced": int(sum(np.hypot(*e) > 2.0 for _, _, e in r)),
                "sigma_um": round(float(self.sig_c), 4) if self.sig_c else None}

    def held(self) -> np.ndarray:
        """per frame: tied to another by an accepted pair or a fitted cross (else it hangs on the stage)"""
        h = np.zeros(len(self.nodes), bool)
        for e in self.edges:
            if e.state == "ok":
                h[e.a] = h[e.b] = True
        for c in self.cross:
            if not c[3]:
                h[c[0]] = True
        return h

    def islands(self) -> int:
        """groups of frames no accepted pair (or shared track) joins: each hangs on the stage alone"""
        parent = list(range(len(self.nodes)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for e in self.edges:
            if e.state == "ok":
                parent[find(e.a)] = find(e.b)
        first = {}
        for t, k in zip(self.obs_t, self.obs_k):
            if t in first:
                parent[find(k)] = find(first[t])
            else:
                first[t] = k
        return len({find(i) for i in range(len(self.nodes))})

    def positions(self) -> np.ndarray:
        return np.array([n.x for n in self.nodes])


def solve_rows(idx, coef, w, rhs, n, x0=None, dev=None, tol=1e-12, maxit=5000):
    """min sum_i w_i (coef_i . x[idx_i] - rhs_i)^2 by preconditioned conjugate gradients (normal equations);
    on the card when `dev` is a CUDA device"""
    if dev is not None and getattr(dev, "type", "cpu") == "cuda":
        return _cg_torch(idx, coef, w, rhs, n, x0, dev, tol, maxit)
    return _cg(idx, coef, w, rhs, n, x0, tol, maxit)


def _cg(idx, coef, w, rhs, n, x0=None, tol=1e-12, maxit=5000):
    def A(x):
        return (coef * x[idx]).sum(axis=1)

    def At(y):
        return np.bincount(idx.ravel(), (coef * y[:, None]).ravel(), minlength=n)

    diag = np.bincount(idx.ravel(), (coef ** 2 * w[:, None]).ravel(), minlength=n)
    diag[diag <= 0] = 1.0
    b = At(w * rhs)
    x = np.zeros(n) if x0 is None else x0.copy()
    r = b - At(w * A(x))
    z = r / diag
    p = z.copy()
    rz = r @ z
    bn = np.linalg.norm(b) + 1e-300
    for _ in range(maxit):
        Ap = At(w * A(p))
        pAp = p @ Ap
        if pAp <= 0:
            break
        a = rz / pAp
        x += a * p
        r -= a * Ap
        if np.linalg.norm(r) < tol * bn:
            break
        z = r / diag
        rz2 = r @ z
        p = z + (rz2 / rz) * p
        rz = rz2
    return x


def _cg_torch(idx, coef, w, rhs, n, x0, dev, tol, maxit):
    import torch
    I = torch.as_tensor(idx, device=dev)
    C = torch.as_tensor(coef, device=dev, dtype=torch.float64)
    Wt = torch.as_tensor(w, device=dev, dtype=torch.float64)
    R = torch.as_tensor(rhs, device=dev, dtype=torch.float64)
    flat = I.reshape(-1)

    def A(x):
        return (C * x[I]).sum(1)

    def At(y):
        return torch.zeros(n, device=dev, dtype=torch.float64).index_add_(0, flat, (C * y[:, None]).reshape(-1))

    diag = torch.zeros(n, device=dev, dtype=torch.float64).index_add_(0, flat, (C * C * Wt[:, None]).reshape(-1))
    diag[diag <= 0] = 1.0
    b = At(Wt * R)
    x = torch.zeros(n, device=dev, dtype=torch.float64) if x0 is None else torch.as_tensor(x0, device=dev, dtype=torch.float64).clone()
    r = b - At(Wt * A(x))
    z = r / diag
    p = z.clone()
    rz = r @ z
    bn = float(torch.linalg.norm(b)) + 1e-300
    for it in range(maxit):
        Ap = At(Wt * A(p))
        pAp = p @ Ap
        if float(pAp) <= 0:
            break
        a = rz / pAp
        x += a * p
        r -= a * Ap
        if it % 10 == 0 and float(torch.linalg.norm(r)) < tol * bn:
            break
        z = r / diag
        rz2 = r @ z
        p = z + (rz2 / rz) * p
        rz = rz2
    return x.cpu().numpy()
