"""The XY pose graph: where every keyframe's centre really is (stage um), from the pictures and the stage.

Unknowns: x_k (2 per keyframe) and a backlash offset b (2) for frames taken while the stage ran X- (its
X+ rows define the frame of reference). Measurements:

    pair a -> b found at d (px, cov C):     x_b - x_a = M d               weight (M C M^T)^-1, robust (Cauchy)
    the stage said s_k:                     x_k - s_k - [dir_k < 0] b = 0  weight 1 / sigma_stage^2
    (optional) a point known to be at P:    x_k + M (u - c) = P            control points, crosses

    E = sum_pairs rho(|r_ab|^2_Sigma) + sum_k |x_k - s_k - b_k|^2 / sigma_s^2 + sum_anchors ...

M (px -> um) is the fixed calibration. Solved by conjugate gradients on the normal equations (sparse: a frame
touches only its neighbours), iteratively reweighted for the Cauchy loss, warm-started from the last solution so
a new frame costs little. A pair the rest disowns (5 sigma after the robust fit) is rejected and reported;
islands (frames tied to the rest by no accepted pair) and the closure of every row-to-row cycle are reported.
"""
from __future__ import annotations

from dataclasses import dataclass, field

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


@dataclass
class Node:
    key: int               # frame id
    s: np.ndarray          # stage reading of its centre (um)
    dir: int               # +1 X+, -1 X-
    row: int
    pas: int = 0
    x: np.ndarray | None = None


class PoseGraph:
    def __init__(self, M: np.ndarray, sigma_stage_um: float = 1.5, cauchy: float = 3.0, backlash: bool = True):
        self.M = np.asarray(M, float)
        self.sig_s = float(sigma_stage_um)
        self.c = float(cauchy)
        self.nodes: list[Node] = []
        self.index: dict[int, int] = {}
        self.edges: list[Edge] = []
        self.anchors: list = []        # (node, u px offset from centre, P um, sigma um)
        self.b = np.zeros(2)
        self.fit_backlash = backlash
        self.stats: dict = {}

    # --- building
    def add_node(self, key, s, dir=1, row=0, pas=0, x0=None) -> int:
        n = Node(key, np.asarray(s, float), int(dir), int(row), int(pas))
        n.x = np.asarray(x0 if x0 is not None else s, float).copy()
        self.index[key] = len(self.nodes)
        self.nodes.append(n)
        return self.index[key]

    def add_edge(self, ka, kb, match, kind) -> Edge:
        e = Edge(self.index[ka], self.index[kb], np.asarray(match.d, float), np.asarray(match.cov, float), kind,
                 match.ncc, match.method, "ok" if match.ok else "rejected", match.alt_d, why=match.why)
        if match.ok and match.ambiguous:
            e.state = "doubtful"
        self.edges.append(e)
        return e

    def predict(self, key_new, ka, d) -> np.ndarray:
        """where a new frame is, from one accepted pair (for the preview, before the next solve)"""
        return self.nodes[self.index[ka]].x + self.M @ np.asarray(d, float)

    # --- solving
    def solve(self, iters: int = 6):
        N = len(self.nodes)
        if N == 0:
            return
        nb = 2 * N
        nun = nb + 2
        x = np.concatenate([np.concatenate([n.x for n in self.nodes]), self.b])
        # pairs disowned by an earlier solve get another chance (the frames round them may have moved since)
        for e in self.edges:
            if e.state == "rejected" and e.why.startswith("disowned"):
                e.state = "ok"
        use = [e for e in self.edges if e.state == "ok"]
        S_inv = []
        for e in use:
            C = self.M @ e.cov @ self.M.T + np.eye(2) * 1e-8
            S_inv.append(np.linalg.cholesky(np.linalg.inv(C)).T)       # L with L^T L = C^-1
        S_inv = np.array(S_inv) if use else np.zeros((0, 2, 2))
        md = np.array([self.M @ e.d for e in use]) if use else np.zeros((0, 2))
        ea = np.array([e.a for e in use], int)
        eb = np.array([e.b for e in use], int)
        dirs = np.array([n.dir for n in self.nodes])
        sk = np.array([n.s for n in self.nodes])
        w_e = np.ones(len(use))
        z = np.zeros(len(use))
        for it in range(iters):
            # rows: whitened pair residuals (2 per pair), stage priors (2 per frame), anchors
            idx, coef, rhs, wts = [], [], [], []
            for k in range(len(use)):
                L = S_inv[k]
                for r in range(2):
                    # L[r] . (x_b - x_a - md)
                    idx.append([2 * eb[k], 2 * eb[k] + 1, 2 * ea[k], 2 * ea[k] + 1, 0, 0])
                    coef.append([L[r, 0], L[r, 1], -L[r, 0], -L[r, 1], 0.0, 0.0])
                    rhs.append(L[r] @ md[k])
                    wts.append(w_e[k])
            for k in range(N):
                for r in range(2):
                    bl = self.fit_backlash and dirs[k] < 0
                    idx.append([2 * k + r, nb + r if bl else 0, 0, 0, 0, 0])
                    coef.append([1.0 / self.sig_s, -1.0 / self.sig_s if bl else 0.0, 0, 0, 0, 0])
                    rhs.append(sk[k, r] / self.sig_s)
                    wts.append(1.0)
            for (k, u, P, sg) in self.anchors:
                off = self.M @ np.asarray(u, float)
                for r in range(2):
                    idx.append([2 * k + r, 0, 0, 0, 0, 0])
                    coef.append([1.0 / sg, 0, 0, 0, 0, 0])
                    rhs.append((P[r] - off[r]) / sg)
                    wts.append(1.0)
            I, Cf, Rh, W = (np.array(idx, np.int64), np.array(coef, float), np.array(rhs, float), np.array(wts, float))
            x = _cg(I, Cf, W, Rh, nun, x)
            if not len(use):
                break
            # Cauchy reweighting on the pairs' whitened residual length
            res = np.stack([x[2 * eb], x[2 * eb + 1]], 1) - np.stack([x[2 * ea], x[2 * ea + 1]], 1) - md
            z = np.linalg.norm(np.einsum("kij,kj->ki", S_inv, res), axis=1)
            w_new = 1.0 / (1.0 + (z / self.c) ** 2)
            if np.max(np.abs(w_new - w_e)) < 1e-3:
                w_e = w_new
                break
            w_e = w_new
        for k, n in enumerate(self.nodes):
            n.x = x[2 * k:2 * k + 2].copy()
        self.b = x[nb:nb + 2].copy() if self.fit_backlash else np.zeros(2)
        # pairs the solution disowns
        Minv = np.linalg.inv(self.M)
        rej = 0
        for k, e in enumerate(use):
            r = Minv @ (self.nodes[e.b].x - self.nodes[e.a].x) - e.d
            e.resid_px = float(np.hypot(*r))
            if len(use) and z[k] > 5.0:
                e.state, e.why = "rejected", f"disowned by the rest ({z[k]:.1f} sigma)"
                rej += 1
        # doubtful pairs (two candidates): the one the solution agrees with, if clearly
        for e in self.edges:
            if e.state != "doubtful" or e.alt_d is None:
                continue
            got = Minv @ (self.nodes[e.b].x - self.nodes[e.a].x)
            d1, d2 = np.hypot(*(got - e.d)), np.hypot(*(got - e.alt_d))
            if d2 < d1 and d1 > 3 * max(0.2, d2):
                e.d, e.alt_d, e.state, e.why = e.alt_d.copy(), e.d.copy(), "ok", "settled by its neighbours (the other candidate)"
            elif d1 < d2 and d2 > 3 * max(0.2, d1):
                e.state, e.why = "ok", "settled by its neighbours"
        self.stats = {"frames": N, "pairs": len(self.edges), "pairs_used": len(use) - rej, "rejected": rej,
                      "doubtful": sum(e.state == "doubtful" for e in self.edges),
                      "backlash_um": self.b.round(4).tolist(), "islands": self.islands()}
        return self.stats

    def islands(self) -> int:
        """groups of frames no accepted pair joins (each hangs on the stage alone)"""
        parent = list(range(len(self.nodes)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for e in self.edges:
            if e.state == "ok":
                parent[find(e.a)] = find(e.b)
        return len({find(i) for i in range(len(self.nodes))})

    def positions(self) -> np.ndarray:
        return np.array([n.x for n in self.nodes])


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
