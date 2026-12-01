"""Frames on the card. A frame is uploaded once (from pinned memory, without blocking), band-passed there
(the lighting and the pixel noise out: the same filter as `match.base.prepare`, by FFT) and kept as float32 while
the VRAM budget allows; the least recently used go first. A frame needed again after it went is read back
through `load(key)` (from the recording on disk): nothing is lost, it only costs time."""
from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np


class FrameStore:
    def __init__(self, dev, budget_bytes: int, hp_sigma: float = 8.0, lp_sigma: float = 0.7, load=None):
        import torch
        self.torch = torch
        self.dev = dev
        self.budget = int(budget_bytes)
        self.hp, self.lp = hp_sigma, lp_sigma
        self.load = load                     # key -> grey float32 image (numpy): for a frame evicted earlier
        self.bp = OrderedDict()              # key -> [H, W] float32 band-passed, on the device
        self.used = 0
        self._filt = {}
        self.uploads = 0
        self.reloads = 0

    def _filter(self, h, w):
        f = self._filt.get((h, w))
        if f is None:
            torch = self.torch
            fy = torch.fft.fftfreq(h, device=self.dev, dtype=torch.float64)[:, None]
            fx = torch.fft.rfftfreq(w, device=self.dev, dtype=torch.float64)[None, :]
            r2 = fx * fx + fy * fy
            g = lambda s: torch.exp(-2 * (math.pi * s) ** 2 * r2) if s > 0 else torch.ones_like(r2)
            f = (g(self.lp) - g(self.hp)).to(torch.float32)
            self._filt[(h, w)] = f
        return f

    def upload(self, img: np.ndarray):
        """numpy grey -> float32 on the device (pinned + non_blocking on CUDA)"""
        torch = self.torch
        if torch.is_tensor(img):                    # already on the card (prepared there)
            return img.to(self.dev).float()
        t = torch.from_numpy(np.ascontiguousarray(img, np.float32))
        if self.dev.type == "cuda":
            t = t.pin_memory().to(self.dev, non_blocking=True)
        return t

    def bandpass(self, g):
        torch = self.torch
        h, w = g.shape
        F = torch.fft.rfft2(g)
        return torch.fft.irfft2(F * self._filter(h, w), s=(h, w))

    def put(self, key, img: np.ndarray, raw=None):
        """store frame `key`; returns (band-passed, raw grey) on the device"""
        g = raw if raw is not None else self.upload(img)
        b = self.bandpass(g)
        self._keep(key, b)
        self.uploads += 1
        return b, g

    def _keep(self, key, b):
        if key in self.bp:
            self.used -= self.bp[key].numel() * 4
        self.bp[key] = b
        self.bp.move_to_end(key)
        self.used += b.numel() * 4
        while self.used > self.budget and len(self.bp) > 2:
            _, old = self.bp.popitem(last=False)
            self.used -= old.numel() * 4

    def shrink(self, keep: float = 0.5):
        """the card ran short (another stitch on it): keep only the newest part of the frames, smaller budget"""
        self.budget = int(self.budget * keep)
        while self.used > self.budget and len(self.bp) > 2:
            _, old = self.bp.popitem(last=False)
            self.used -= old.numel() * 4

    def get(self, key):
        b = self.bp.get(key)
        if b is not None:
            self.bp.move_to_end(key)
            return b
        if self.load is None:
            raise KeyError(f"frame {key} is no longer on the card and cannot be read back")
        self.reloads += 1
        img = self.load(key)
        if isinstance(img, np.ndarray):
            b, _ = self.put(key, img)
        else:
            b, _ = self.put(key, None, raw=img)
        return b

    def __contains__(self, key):
        return key in self.bp
