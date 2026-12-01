"""The map's tiles drawn on the card (canvas.TiledCanvas.render_tile, the same rules): for every pixel of a
tile the frame whose centre is nearest (a soft frame only where nothing else covers), every object seen whole
from its owner frame, then one bilinear sample of that frame's half-resolution colour (grid_sample), times the
frame's gain. Frames' colours are kept on the card (least recently used out)."""
from __future__ import annotations

from collections import OrderedDict

import numpy as np


class GpuRender:
    def __init__(self, prep, raw_of, cache: int = 160):
        import torch
        import torch.nn.functional as F
        self.torch, self.F = torch, F
        self.prep = prep
        self.dev = prep.dev
        self.raw_of = raw_of                    # key -> (raw numpy, fmt, bits)
        self.cache: OrderedDict = OrderedDict()
        self.n = cache
        self.masks = {}                         # (key, j) -> mask tensor

    def colour(self, key):
        c = self.cache.get(key)
        if c is None:
            raw, fmt, bits = self.raw_of(key)
            c = self.prep.colour(self.prep.upload(raw), fmt, bits)
            c = c.permute(2, 0, 1).contiguous().half()      # [3, h2, w2]
            self.cache[key] = c
            while len(self.cache) > self.n:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(key)
        return c

    def forget(self, key):
        self.cache.pop(key, None)

    def render(self, cv, ti, tj):
        torch, F = self.torch, self.F
        dev = self.dev
        T = cv.tile
        ii = torch.arange(T, device=dev, dtype=torch.float64)
        X = (cv.origin[0] + (ti * T + ii + 0.5) * cv.s)[None, :].expand(T, T)
        Y = (cv.origin[1] - (tj * T + ii + 0.5) * cv.s)[:, None].expand(T, T)
        bx0, bx1 = float(X[0, 0]), float(X[0, -1])
        by0, by1 = float(Y[-1, 0]), float(Y[0, 0])
        near = [k for k, x in cv.frames.items() if not (x[0] + cv.half[0] < bx0 or x[0] - cv.half[0] > bx1
                                                        or x[1] + cv.half[1] < by0 or x[1] - cv.half[1] > by1)]
        own = torch.full((T, T), -1, dtype=torch.int64, device=dev)
        cover = torch.zeros((T, T), dtype=torch.uint8, device=dev)
        Mi = cv.Minv
        cw, ch = (cv.w - 1) / 2, (cv.h - 1) / 2
        if near:
            xs = torch.tensor(np.array([cv.frames[k] for k in near]), device=dev, dtype=torch.float64)
            dX = X[None] - xs[:, 0, None, None]
            dY = Y[None] - xs[:, 1, None, None]
            du = Mi[0, 0] * dX + Mi[0, 1] * dY
            dv = Mi[1, 0] * dX + Mi[1, 1] * dY
            u, v = du + cw, dv + ch
            inside = (u >= 0) & (v >= 0) & (u <= cv.w - 1) & (v <= cv.h - 1)
            soft = torch.tensor([10.0 if k in cv.soft else 0.0 for k in near], device=dev, dtype=torch.float64)
            dist = du * du / cv.w ** 2 + dv * dv / cv.h ** 2 + soft[:, None, None]
            dist = torch.where(inside, dist, torch.full_like(dist, float("inf")))
            best = dist.argmin(0)
            has = inside.any(0)
            keys = torch.tensor(near, device=dev, dtype=torch.int64)
            own = torch.where(has, keys[best], own)
            cover = inside.sum(0).clamp(max=255).to(torch.uint8)
        # objects seen whole: all of each from its owner
        if cv.registry is not None:
            for g in cv.registry.groups:
                if g.owner is None or g.box[2] < bx0 or g.box[0] > bx1 or g.box[3] < by0 or g.box[1] > by1:
                    continue
                k, j = g.owner
                if k not in cv.frames:
                    continue
                o = cv.registry.per_frame[k][j]
                sel = (X >= g.box[0] - cv.s) & (X <= g.box[2] + cv.s) & (Y >= g.box[1] - cv.s) & (Y <= g.box[3] + cv.s)
                if not bool(sel.any()):
                    continue
                x = cv.frames[k]
                Xs, Ys = X[sel], Y[sel]
                u = Mi[0, 0] * (Xs - x[0]) + Mi[0, 1] * (Ys - x[1]) + cw
                v = Mi[1, 0] * (Xs - x[0]) + Mi[1, 1] * (Ys - x[1]) + ch
                mt = self.masks.get((k, j))
                if mt is None:
                    mt = self.masks[(k, j)] = torch.as_tensor(o.mask, device=dev)
                mx = torch.floor((u - o.box[0]) / 2).long()
                my = torch.floor((v - o.box[1]) / 2).long()
                mh, mw = mt.shape
                ok = (mx >= 0) & (my >= 0) & (mx < mw) & (my < mh)
                hit = torch.zeros_like(ok)
                hit[ok] = mt[my[ok], mx[ok]]
                idx = torch.nonzero(sel.reshape(-1)).squeeze(1)[hit]
                own.view(-1)[idx] = k
        out = torch.zeros((3, T, T), device=dev)
        for key in torch.unique(own[own >= 0]).tolist():
            m = own == key
            img = self.colour(key)
            h2, w2 = img.shape[1], img.shape[2]
            x = cv.frames[key]
            u = Mi[0, 0] * (X - x[0]) + Mi[0, 1] * (Y - x[1]) + cw
            v = Mi[1, 0] * (X - x[0]) + Mi[1, 1] * (Y - x[1]) + ch
            cu = ((u - 0.5) / 2).clamp(0, w2 - 1)
            cvv = ((v - 0.5) / 2).clamp(0, h2 - 1)
            grid = torch.stack([2 * cu / max(w2 - 1, 1) - 1, 2 * cvv / max(h2 - 1, 1) - 1], -1).float()[None]
            val = F.grid_sample(img.float()[None], grid, mode="bilinear", padding_mode="border", align_corners=True)[0]
            out = torch.where(m[None], val * cv.gain.get(key, 1.0), out)
        rgb = out.round().clamp(1, 255).to(torch.uint8).permute(1, 2, 0)
        rgb[own < 0] = 0
        return rgb.cpu().numpy(), own.cpu().numpy(), cover.cpu().numpy()
