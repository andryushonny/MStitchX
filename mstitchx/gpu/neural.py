"""The neural part: XFeat (verlab/accelerated_features, Apache-2.0) keypoints and descriptors, once per frame,
kept on the card; LighterGlue (XFeat's LightGlue, through kornia, Apache-2.0) matches a new frame with all its
partners in one batch (pairs with equal keypoint counts go together; mixed precision on CUDA). The translation
of a pair is voted on the card: every correspondence's own shift, the largest group within `inlier_px` (and the
second, a periodic structure's other candidate).

Weights: torch.hub (github, first use) or a local clone (MSTITCHX_XFEAT=path to accelerated_features, with its
weights/ inside: no network)."""
from __future__ import annotations

import os
import sys
from collections import OrderedDict

import numpy as np


def load_xfeat(dev, top_k, repo=None):
    import torch
    repo = repo or os.environ.get("MSTITCHX_XFEAT")
    if repo:
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from modules.xfeat import XFeat
        model = XFeat(weights=os.path.join(repo, "weights", "xfeat.pt"), top_k=top_k)
    else:
        model = torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True, top_k=top_k, trust_repo=True)
    model.net.to(dev).eval()
    model.dev = dev
    return model


def load_lighterglue(model, dev, mixed: bool):
    """XFeat's LighterGlue, on our device; no point pruning (pairs batch together), mixed precision on CUDA"""
    import importlib
    mod = importlib.import_module(type(model).__module__.replace("xfeat", "lighterglue"))
    lg = mod.LighterGlue()
    lg.net.to(dev).eval()
    lg.dev = dev
    lg.net.conf.width_confidence = -1
    lg.net.conf.depth_confidence = -1
    lg.net.conf.mp = bool(mixed)
    return lg


class Neural:
    def __init__(self, dev, top_k: int = 2048, mode: str = "lighterglue", min_conf: float = 0.1, repo=None,
                 cache: int = 600):
        import torch
        self.torch = torch
        self.dev = dev
        self.top_k = top_k
        self.mode = mode                       # lighterglue | mnn (XFeat's mutual nearest neighbours)
        self.min_conf = min_conf
        self.model = load_xfeat(dev, top_k, repo)
        self.lg = load_lighterglue(self.model, dev, dev.type == "cuda") if mode == "lighterglue" else None
        self.feats: OrderedDict = OrderedDict()
        self.cache = cache

    def features(self, key, g):
        """g: [H, W] float32 grey on the device (flat-fielded). Keypoints in full-resolution px."""
        torch = self.torch
        H, W = g.shape
        s = g[::4, ::4].reshape(-1)
        lo, hi = torch.quantile(s.float(), torch.tensor([0.005, 0.995], device=g.device)).tolist()
        x = ((g - lo) / max(hi - lo, 1e-6)).clamp(0, 1)[None, None]
        with torch.inference_mode():
            f = self.model.detectAndCompute(x, top_k=self.top_k)[0]
        f = {"keypoints": f["keypoints"].float(), "descriptors": f["descriptors"], "scores": f["scores"],
             "image_size": (W, H)}
        self.feats[key] = f
        self.feats.move_to_end(key)
        while len(self.feats) > self.cache:
            self.feats.popitem(last=False)
        return f

    def has(self, key):
        return key in self.feats

    def match(self, pairs):
        """pairs [(ka, kb)] -> per pair (pa (n, 2), pb (n, 2), ia (n,), ib (n,)) numpy, or None"""
        torch = self.torch
        out = [None] * len(pairs)
        groups = {}
        for i, (ka, kb) in enumerate(pairs):
            fa, fb = self.feats.get(ka), self.feats.get(kb)
            if fa is None or fb is None or len(fa["keypoints"]) < 8 or len(fb["keypoints"]) < 8:
                continue
            groups.setdefault((len(fa["keypoints"]), len(fb["keypoints"])), []).append(i)
        for (m, n), idx in groups.items():
            fa = [self.feats[pairs[i][0]] for i in idx]
            fb = [self.feats[pairs[i][1]] for i in idx]
            with torch.inference_mode():
                if self.lg is not None:
                    W, H = fa[0]["image_size"]
                    size = torch.tensor([[W, H]] * len(idx), device=self.dev)
                    self.lg.net.conf.filter_threshold = self.min_conf
                    r = self.lg.net({"image0": {"keypoints": torch.stack([f["keypoints"] for f in fa]),
                                                "descriptors": torch.stack([f["descriptors"] for f in fa]),
                                                "image_size": size},
                                     "image1": {"keypoints": torch.stack([f["keypoints"] for f in fb]),
                                                "descriptors": torch.stack([f["descriptors"] for f in fb]),
                                                "image_size": size}})
                    mm = r["matches"]
                else:
                    mm = []
                    for a, b in zip(fa, fb):
                        i0, i1 = self.model.match(a["descriptors"], b["descriptors"], min_cossim=0.82)
                        mm.append(torch.stack([i0, i1], 1))
            for j, i in enumerate(idx):
                ii = mm[j]
                if ii is None or len(ii) == 0:
                    continue
                ia, ib = ii[:, 0], ii[:, 1]
                out[i] = (fa[j]["keypoints"][ia].cpu().numpy().astype(float), fb[j]["keypoints"][ib].cpu().numpy().astype(float),
                          ia.cpu().numpy(), ib.cpu().numpy())
        return out


def vote(t, prior, radius, inlier_px, groups=2):
    """translations t (n, 2) of single correspondences: the largest consistent groups near the prior.
    Returns [(count, median shift (2,), member mask over t)]. O(n): counts on a grid of inlier_px cells, each
    cell with its 8 neighbours; the best block's points give the centre."""
    t = np.asarray(t, float)
    near = np.hypot(*(t - prior).T) <= radius
    out = []
    left = near.copy()
    for _ in range(groups):
        if left.sum() < 3:
            break
        tl = t[left]
        q = np.floor(tl / inlier_px).astype(np.int64)
        cells, inv, cnt = np.unique(q, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        lut = {tuple(c): k for k, c in enumerate(cells)}
        block = np.array([sum(cnt[lut[(c[0] + i, c[1] + j)]] for i in (-1, 0, 1) for j in (-1, 0, 1)
                              if (c[0] + i, c[1] + j) in lut) for c in cells])
        b = cells[int(np.argmax(block))]
        inb = np.all(np.abs(q - b) <= 1, axis=1)
        c = np.median(tl[inb], axis=0)
        mem = left & (np.hypot(*(t - c).T) <= inlier_px)
        if mem.sum() >= 3:
            c = np.median(t[mem], axis=0)
            mem = left & (np.hypot(*(t - c).T) <= inlier_px)
        out.append((int(mem.sum()), c, mem))
        left &= ~(np.hypot(*(t - c).T) <= 3 * inlier_px)
    return out
