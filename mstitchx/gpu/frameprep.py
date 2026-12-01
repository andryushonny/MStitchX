"""Everything done to a frame before it is matched, on the card: the sensor's pixels uploaded once (raw
uint8/uint16: the fewest bytes over the bus), the Bayer mosaic made grey (the same 3x3 binomial as
`record.bayer_grey`), the flat field divided out, and from that one grey frame, without it leaving the card:

    stats        saturated share, median (exposure check)
    small        the eighth-size grey (the overlaps' brightness: gains), to the CPU (~20 kB)
    object masks half resolution: background (FFT blur ~20 um) out, robust noise, what stands out, opened and
                 grown (max-pool) - only the two bool masks go to the CPU, where connected parts are labelled
                 (scipy on a bool image: milliseconds; labelling is a sequential job the CPU does better)
    cross places the crosses' four-arm score at the frame's axes (cumulative sums along rows and columns), local
                 maxima: only the candidates' positions go to the CPU, where each is refined on a small crop
    colour       the half-resolution colour of a Bayer frame for the map (each cell one pixel), flat-fielded

Same mathematics as the CPU code (objects.find, crosses.find_crosses' first pass, canvas.colour_half): the card
only does it faster; float32 throughout, the medians on a subsample."""
from __future__ import annotations

import math

import numpy as np


class FramePrep:
    def __init__(self, dev):
        import torch
        import torch.nn.functional as F
        self.torch, self.F = torch, F
        self.dev = dev
        self.flat = None
        self.flat_half = None
        self._g = {}

    # --- pixels
    def set_flat(self, flat: np.ndarray | None):
        if flat is None:
            self.flat = self.flat_half = None
            return
        t = self.torch.as_tensor(np.ascontiguousarray(flat, np.float32), device=self.dev).clamp(min=0.05)
        self.flat = t
        h2, w2 = t.shape[0] // 2, t.shape[1] // 2
        fh = self.F.avg_pool2d(t[None, None, :2 * h2, :2 * w2], 2)[0, 0]
        self.flat_half = (fh / fh.mean()).clamp(min=0.05)

    def upload(self, raw: np.ndarray):
        torch = self.torch
        a = np.ascontiguousarray(raw)
        if a.dtype == np.uint16:
            a = a.astype(np.int32)            # torch has no uint16 on every version: widened on the CPU side
        t = torch.from_numpy(a)
        if self.dev.type == "cuda":
            t = t.pin_memory().to(self.dev, non_blocking=True)
        return t.float()

    def grey(self, raw_t, fmt: str):
        """the sensor's pixels -> grey (Bayer: 3x3 binomial, edges reflected), flat field out"""
        g = raw_t
        if fmt.startswith("bayer"):
            k = self.torch.tensor([0.25, 0.5, 0.25], device=self.dev)
            p = self.F.pad(g[None, None], (1, 1, 1, 1), mode="reflect")
            p = self.F.conv2d(p, k.view(1, 1, 3, 1))
            g = self.F.conv2d(p, k.view(1, 1, 1, 3))[0, 0]
        if self.flat is not None and self.flat.shape == g.shape:
            g = g / self.flat
        return g.contiguous()

    def colour(self, raw_t, fmt: str, bits: int | None):
        """half-resolution colour [h/2, w/2, 3] in 8-bit units, flat-fielded (as canvas.colour_half)"""
        a = raw_t
        if bits is None:
            mx = float(a.max())
            bits = 8 if mx <= 255 else 16 if mx > 4095 else 12
        a = a * 2.0 ** -(max(int(bits), 8) - 8)
        h, w = a.shape[0] // 2, a.shape[1] // 2
        a = a[:2 * h, :2 * w]
        pat = fmt[6:8] if fmt.startswith("bayer") else ""
        at = {"rg": ((0, 0), (1, 1)), "gr": ((1, 0), (0, 1)), "gb": ((0, 1), (1, 0)), "bg": ((1, 1), (0, 0))}.get(pat)
        if at is None:
            g = self.F.avg_pool2d(a[None, None], 2)[0, 0]
            c = self.torch.stack([g, g, g], -1)
        else:
            (rx, ry), (bx, by) = at
            R = a[ry::2, rx::2]
            B = a[by::2, bx::2]
            G = 0.5 * (a[ry::2, 1 - rx::2] + a[1 - ry::2, rx::2])
            c = self.torch.stack([R, G, B], -1)
        if self.flat_half is not None and self.flat_half.shape == c.shape[:2]:
            c = c / self.flat_half[..., None]
        return c

    # --- what is learnt from the grey frame
    def stats(self, g, bits: int):
        top = 2.0 ** bits - 1
        sat = float((g >= 0.98 * top).float().mean())
        med = float(self.torch.quantile(g[::4, ::4].reshape(-1), 0.5))
        return sat, med, top

    def small(self, g, k: int = 8):
        h, w = g.shape[0] // k, g.shape[1] // k
        return self.F.avg_pool2d(g[None, None, :k * h, :k * w], k)[0, 0].cpu().numpy()

    def _gauss(self, h, w, sigma):
        key = (h, w, round(sigma, 3))
        f = self._g.get(key)
        if f is None:
            torch = self.torch
            fy = torch.fft.fftfreq(h, device=self.dev)[:, None]
            fx = torch.fft.rfftfreq(w, device=self.dev)[None, :]
            f = torch.exp(-2 * (math.pi * sigma) ** 2 * (fx * fx + fy * fy))
            self._g[key] = f
        return f

    def blur(self, img, sigma):
        """Gaussian by FFT, edges reflected (as objects._blur / crosses.blur)"""
        h, w = img.shape
        p = int(3 * sigma) + 1
        p = min(p, h - 1, w - 1)
        a = self.F.pad(img[None, None], (p, p, p, p), mode="reflect")[0, 0]
        H, W = a.shape
        out = self.torch.fft.irfft2(self.torch.fft.rfft2(a) * self._gauss(H, W, sigma), s=(H, W))
        return out[p:p + h, p:p + w]

    def _mad(self, x):
        s = x[::2, ::2].reshape(-1)
        med = self.torch.quantile(s, 0.5) if s.numel() <= 16_000_000 else s.median()
        return med, 1.4826 * self.torch.quantile((s - med).abs(), 0.5)

    def object_masks(self, g, um_per_px: float, k: float = 3.5, margin_um: float = 1.0, bg_um: float = 20.0):
        """(core, grown) bool masks at half resolution, as numpy (objects.find's first half)"""
        F = self.F
        h, w = g.shape
        hh, ww = h // 2, w // 2
        g2 = F.avg_pool2d(g[None, None, :2 * hh, :2 * ww], 2)[0, 0]
        s2 = 2 * um_per_px
        d = g2 - self.blur(g2, max(2.0, bg_um / s2))
        db = self.blur(d, 1.0)
        med, sig = self._mad(db)
        core = (db - med).abs() > k * (sig + 1e-9)
        # opening: erosion then dilation (3x3), single noisy pixels out
        cf = core.float()[None, None]
        er = 1.0 - F.max_pool2d(1.0 - cf, 3, stride=1, padding=1)
        op = F.max_pool2d(er, 3, stride=1, padding=1)
        grow = max(1, int(round(margin_um / s2)))
        m = F.max_pool2d(op, 2 * grow + 1, stride=1, padding=grow)
        return op[0, 0].bool().cpu().numpy(), m[0, 0].bool().cpu().numpy()

    def cross_candidates(self, g, um_per_px: float, arm_um: float = 5.0, width_um: float = 0.2, z_min: float = 4.0,
                         most: int = 60):
        """where crosses may be (frame px, score): the four arms' means at the frame's axes, each arm standing
        out of the noise; local maxima. (crosses.find_crosses at angle 0, on the card)"""
        torch, F = self.torch, self.F
        wpx = max(1.0, width_um / um_per_px)
        d = self.blur(g, max(0.6, 0.35 * wpx)) - self.blur(g, max(3.0, 4 * wpx))
        L = int(0.8 * arm_um / um_per_px)
        c0 = int(max(2, 2 * wpx))
        if L < c0 + 4:
            return []
        h, w = d.shape
        n = L - c0 + 1
        C = F.pad(torch.cumsum(d, 1), (1, 0))                 # C[:, x] = sum d[:, :x]
        Cy = F.pad(torch.cumsum(d, 0), (0, 0, 1, 0))
        nan = torch.full_like(d, float("nan"))
        R, Lf, D, U = nan.clone(), nan.clone(), nan.clone(), nan.clone()
        xs = torch.arange(w, device=self.dev)
        ys = torch.arange(h, device=self.dev)
        ok = xs + L < w
        R[:, ok] = (C[:, xs[ok] + L + 1] - C[:, xs[ok] + c0]) / n
        ok = xs - L >= 0
        Lf[:, ok] = (C[:, xs[ok] - c0 + 1] - C[:, xs[ok] - L]) / n
        ok = ys + L < h
        D[ok] = (Cy[ys[ok] + L + 1] - Cy[ys[ok] + c0]) / n
        ok = ys - L >= 0
        U[ok] = (Cy[ys[ok] - c0 + 1] - Cy[ys[ok] - L]) / n
        arms = torch.stack([R, Lf, D, U])
        fin = arms[torch.isfinite(arms)]
        if not fin.numel():
            return []
        sub = fin[::max(1, fin.numel() // 2_000_000)]
        m = torch.quantile(sub, 0.5)
        sig = 1.4826 * torch.quantile((sub - m).abs(), 0.5)
        best = None
        for sign in (1.0, -1.0):
            sc = torch.nan_to_num((sign * arms).amin(0) / sig.clamp(min=1e-9), nan=-1e9)
            best = sc if best is None else torch.maximum(best, sc)
        # the largest within the arm's length round each pixel: a box maximum is separable (rows, then columns)
        mx = F.max_pool2d(best[None, None], (1, 2 * L + 1), stride=1, padding=(0, L))
        mx = F.max_pool2d(mx, (2 * L + 1, 1), stride=1, padding=(L, 0))[0, 0]
        lm = mx == best
        cand = (best >= z_min) & lm
        idx = torch.nonzero(cand)
        if not len(idx):
            return []
        z = best[idx[:, 0], idx[:, 1]]
        o = torch.argsort(z, descending=True)[:most]
        idx, z = idx[o].cpu().numpy(), z[o].cpu().numpy()
        return [(float(x), float(y), float(zz)) for (y, x), zz in zip(idx, z)]

    def fine_energy(self, b):
        """the finest detail of a (band-passed) image: the variance of its Laplacian"""
        lap = b[1:-1, 1:-1] * 4 - b[:-2, 1:-1] - b[2:, 1:-1] - b[1:-1, :-2] - b[1:-1, 2:]
        return float(lap.var())
