"""`mstitchx gpu`: what the card is and what one frame costs on it, step by step (a synthetic 1296 x 972 frame
pair: band-limited texture, shifted by a known sub-pixel amount). Prints the time of each step, the error of the
measured shift, and how many partners per frame fit at a given frame interval."""
from __future__ import annotations

import json
import time

import numpy as np


def _texture(h, w, seed=0):
    rng = np.random.default_rng(seed)
    f = np.fft.rfft2(rng.normal(size=(h, w)))
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
    f *= np.exp(-(fx ** 2 + fy ** 2) / (2 * 0.06 ** 2))
    return np.fft.irfft2(f, s=(h, w))


def _shifted(base, d, h, w):
    """frame b: b(u) = a(u + d), cut from a larger texture (exact sub-pixel shift by the Fourier theorem)"""
    H, W = base.shape
    F = np.fft.rfft2(base)
    fy, fx = np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None, :]
    sh = np.fft.irfft2(F * np.exp(2j * np.pi * (fx * d[0] + fy * d[1])), s=(H, W))
    return sh[:h, :w]


def main(pairs=8, frames_interval_s=0.25):
    import torch
    from . import device, info, setup
    from .engine import GpuMatcher
    dev = device()
    setup(dev)
    print(json.dumps(info(dev), indent=1))
    h, w = 972, 1296
    base = _texture(h + 400, w + 400)
    lo, hi = base.min(), base.max()
    norm = lambda x: ((x - lo) / (hi - lo) * 3000 + 500).astype(np.float32)
    a = norm(base[:h, :w])
    rng = np.random.default_rng(1)
    shifts = [np.array([rng.uniform(5, 300), rng.uniform(5, 200)]) for _ in range(pairs)]
    bs = [norm(_shifted(base, d, h, w)) for d in shifts]
    try:
        m = GpuMatcher(neural=True, dev=dev)
    except Exception as e:
        print(f"neural part unavailable ({type(e).__name__}: {e}); measuring the batched phase correlation only")
        m = GpuMatcher(neural=False, dev=dev)
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    m.add_frame(0, a)                      # warm-up (cuDNN picks its kernels, the networks load)
    for k, b in enumerate(bs):
        m.add_frame(k + 1, b)
    m.match_many([(0, k + 1, "row", shifts[k] + rng.normal(0, 5, 2), 120.0) for k in range(pairs)])
    sync()
    t = time.perf_counter()
    for k in range(pairs):
        m.add_frame(100 + k, bs[k])
    sync()
    t_frame = (time.perf_counter() - t) / pairs
    jobs = [(0, 100 + k, "row", shifts[k] + rng.normal(0, 5, 2), 120.0) for k in range(pairs)]
    t = time.perf_counter()
    res = m.match_many(jobs)
    sync()
    t_pairs = time.perf_counter() - t
    m.profile = {}
    m.match_many(jobs)                     # again, step by step (the card waited for after each step)
    prof, m.profile = m.profile, None
    err = [float(np.hypot(*(r[2].d - shifts[k]))) for k, r in enumerate(res)]
    print(f"per frame (upload, band-pass{', XFeat' if m.neural else ''}): {t_frame * 1000:.1f} ms")
    print(f"{pairs} pairs at once ({'LighterGlue + ' if m.neural else ''}phase correlation + Gauss-Newton + quarters): "
          f"{t_pairs * 1000:.1f} ms, {t_pairs / pairs * 1000:.1f} ms per pair")
    print("step by step:")
    for k, v in prof.items():
        print(f"  {k:34s} {v * 1000:8.1f} ms")
    print(f"shift error: median {np.median(err):.4f} px, max {np.max(err):.4f} px; accepted {sum(r[2].ok for r in res)}/{pairs}")
    for dt in (0.1, 0.25, 0.5):
        print(f"a frame every {dt:.2f} s: {m.pairs_budget(dt, 2)} partners per frame fit")
    # what a frame goes through before matching, and drawing one map tile (all on the card)
    from .frameprep import FramePrep
    P = FramePrep(dev)
    raw = np.clip(a, 0, 4095).astype(np.uint16)
    def tm(f, n=5):
        f()
        sync()
        t = time.perf_counter()
        for _ in range(n):
            f()
        sync()
        return (time.perf_counter() - t) / n * 1000
    g = P.grey(P.upload(raw), "bayer_rg16")
    print("per frame, before matching:")
    print(f"  upload + Bayer -> grey + flat       {tm(lambda: P.grey(P.upload(raw), 'bayer_rg16')):8.1f} ms")
    print(f"  exposure stats + eighth-size grey   {tm(lambda: (P.stats(g, 12), P.small(g))):8.1f} ms")
    print(f"  object masks                        {tm(lambda: P.object_masks(g, 0.044)):8.1f} ms")
    print(f"  cross candidates                    {tm(lambda: P.cross_candidates(g, 0.044)):8.1f} ms")
    print(f"  map colour (half resolution)        {tm(lambda: P.colour(P.upload(raw), 'bayer_rg16', 12)):8.1f} ms")
    if dev.type == "cuda":
        print(f"VRAM peak {torch.cuda.max_memory_allocated(dev) / 2 ** 20:.0f} MB")


if __name__ == "__main__":
    main()
