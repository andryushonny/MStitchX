"""Measurements for many pairs at once, on the card. The same mathematics as the classical matcher
(`match.phasecorr`, `match.base.refine_lk`), batched:

    phase correlation   the overlaps of all pairs of a new frame windowed and padded to one size, one batched
                        real FFT, the cross-power spectrum partly whitened, local maxima within the stage's reach
    NCC                 of every candidate over the whole true overlap (integer shifts: plain slices)
    Gauss-Newton (LK)   inverse-compositional translation on the full overlap of every pair at once: B's gradient
                        and box packed once, each iteration one grid_sample of A for the whole batch; the same on
                        the four quarters of every overlap (how far independent parts disagree)
    patches             the same refinement for thousands of small patches (keypoint tracks): one grid_sample

Precision: bilinear sampling with align_corners (pixel i at coordinate i, as `match.base.sample`), coordinates
built in float64 before they are cast, sums in float32 over ~10^6 pixels (pairwise on the card), the 2x2 solves
in float64. Agrees with the CPU code to ~1e-4 px."""
from __future__ import annotations

import math

import numpy as np

from ..match.base import overlap_box


def _torch():
    import torch
    import torch.nn.functional as F
    return torch, F


def _hann2(h, w, dev):
    torch, _ = _torch()
    return torch.outer(torch.hann_window(h, periodic=False, device=dev), torch.hann_window(w, periodic=False, device=dev))


def phase_corr(As, Bs, d0s, radius, peaks=6, power=0.7, chunk_px=8e6):
    """candidates for each pair: integer shifts (np [k, 2], best first) or None (no overlap)"""
    torch, F = _torch()
    out = [None] * len(As)
    crops = []
    for p, (A, B, d0) in enumerate(zip(As, Bs, d0s)):
        x0, y0, x1, y1 = overlap_box(A.shape, B.shape, d0, inset=0)
        if x1 - x0 < 16 or y1 - y0 < 16:
            continue
        dx, dy = int(d0[0]), int(d0[1])
        crops.append((p, B[y0:y1, x0:x1], A[y0 + dy:y1 + dy, x0 + dx:x1 + dx]))
    if not crops:
        return out
    Hm = max(c[1].shape[0] for c in crops)
    Wm = max(c[1].shape[1] for c in crops)
    Hm, Wm = Hm + (Hm % 2), Wm + (Wm % 2)          # even sizes: the fastest real FFTs
    dev = crops[0][1].device
    rad = radius if np.ndim(radius) else [radius] * len(As)
    ry = torch.fft.fftfreq(Hm, device=dev) * Hm
    rx = torch.fft.fftfreq(Wm, device=dev) * Wm
    n_chunk = max(1, int(chunk_px // (Hm * Wm)))
    for c0 in range(0, len(crops), n_chunk):
        part = crops[c0:c0 + n_chunk]
        P = len(part)
        fa = torch.zeros((P, Hm, Wm), device=dev)
        fb = torch.zeros((P, Hm, Wm), device=dev)
        reach = torch.zeros((P, Hm, Wm), dtype=torch.bool, device=dev)
        for i, (p, bb, aa) in enumerate(part):
            h, w = bb.shape
            win = _hann2(h, w, dev)
            fb[i, :h, :w] = bb * win
            fa[i, :h, :w] = aa * win
            r = float(rad[p])
            reach[i] = (ry.abs()[:, None] <= r) & (rx.abs()[None, :] <= r)
        R = torch.fft.rfft2(fa) * torch.conj(torch.fft.rfft2(fb))
        R = R / (R.abs() ** power + 1e-12)
        c = torch.fft.irfft2(R, s=(Hm, Wm))
        # local maxima (5x5, circular), within the reach, the strongest `peaks`
        cp = F.pad(c[:, None], (2, 2, 2, 2), mode="circular")
        lm = F.max_pool2d(cp, 5, stride=1)[:, 0] == c
        sc = torch.where(lm & reach, c, torch.full_like(c, -math.inf)).reshape(P, -1)
        v, k = torch.topk(sc, min(peaks, sc.shape[1]), dim=1)
        v, k = v.cpu().numpy(), k.cpu().numpy()
        rxn, ryn = rx.cpu().numpy(), ry.cpu().numpy()
        for i, (p, _, _) in enumerate(part):
            good = np.isfinite(v[i])
            iy, ix = np.divmod(k[i][good], Wm)
            d0 = np.round(np.asarray(d0s[p], float))
            out[p] = d0[None, :] + np.stack([rxn[ix], ryn[iy]], 1)
    return out


def ncc_int(A, B, d, inset=2):
    """NCC of the overlap at an integer shift (slices); (ncc, pixels)"""
    torch, _ = _torch()
    dx, dy = int(round(d[0])), int(round(d[1]))
    x0, y0, x1, y1 = overlap_box(A.shape, B.shape, (dx, dy), inset=inset)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return -1.0, 0
    b = B[y0:y1, x0:x1]
    a = A[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    a = a - a.mean()
    b = b - b.mean()
    den = torch.sqrt((a * a).sum() * (b * b).sum())
    return (float((a * b).sum() / den) if float(den) > 0 else -1.0), int(a.numel())


def ncc_many(As, Bs, ds):
    """NCC at sub-pixel shifts for many pairs (bilinear), via one LK-style sampling pass"""
    torch, _ = _torch()
    res = []
    for A, B, d in zip(As, Bs, ds):
        d = np.asarray(d, float)
        if np.allclose(d, np.round(d), atol=1e-9):
            res.append(ncc_int(A, B, d))
            continue
        x0, y0, x1, y1 = overlap_box(A.shape, B.shape, d, inset=2)
        if x1 - x0 < 8 or y1 - y0 < 8:
            res.append((-1.0, 0))
            continue
        a, ok = _sample_box(A, x0, y0, x1, y1, d)
        b = B[y0:y1, x0:x1]
        a, b = a[ok], b[ok]
        a = a - a.mean()
        b = b - b.mean()
        den = torch.sqrt((a * a).sum() * (b * b).sum())
        res.append(((float((a * b).sum() / den) if float(den) > 0 else -1.0), int(ok.sum())))
    return res


def _sample_box(A, x0, y0, x1, y1, d):
    torch, F = _torch()
    H, W = A.shape
    dev = A.device
    u = torch.arange(x0, x1, device=dev, dtype=torch.float64) + float(d[0])
    v = torch.arange(y0, y1, device=dev, dtype=torch.float64) + float(d[1])
    gx = (2 * u / (W - 1) - 1).float()[None, :].expand(len(v), -1)
    gy = (2 * v / (H - 1) - 1).float()[:, None].expand(-1, len(u))
    a = F.grid_sample(A[None, None], torch.stack([gx, gy], -1)[None], mode="bilinear", padding_mode="zeros",
                      align_corners=True)[0, 0]
    ok = ((u >= 0) & (u < W - 1))[None, :] & ((v >= 0) & (v < H - 1))[:, None]
    return a, ok


def lk(As, Bs, ds, boxes=None, iters=20, tol=5e-4, inset=4, chunk_px=8e6):
    """Translation by inverse-compositional Gauss-Newton for many pairs at once:
    min sum (A(u + d) - B(u))^2 over B's box (the overlap at d unless given). As `match.base.refine_lk`.
    Returns d [P, 2], cov [P, 2, 2] (px^2), rms [P], pixels used [P] (numpy)."""
    torch, F = _torch()
    P = len(As)
    d_out = np.array([np.asarray(d, float) for d in ds]).reshape(P, 2)
    cov_out = np.tile(np.eye(2) * 1e6, (P, 1, 1))
    rms_out = np.full(P, np.inf)
    used_out = np.zeros(P, int)
    probs = []
    for p in range(P):
        bx = boxes[p] if boxes is not None else overlap_box(As[p].shape, Bs[p].shape, d_out[p], inset=inset)
        x0, y0, x1, y1 = bx
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        probs.append((p, (x0, y0, x1, y1)))
    if not probs:
        return d_out, cov_out, rms_out, used_out
    hb = max(b[3] - b[1] for _, b in probs)
    wb = max(b[2] - b[0] for _, b in probs)
    per = max(1, int(chunk_px // (hb * wb)))
    for c0 in range(0, len(probs), per):
        part = probs[c0:c0 + per]
        _lk_batch(part, As, Bs, d_out, cov_out, rms_out, used_out, hb, wb, iters, tol)
    return d_out, cov_out, rms_out, used_out


def _lk_batch(part, As, Bs, d_out, cov_out, rms_out, used_out, hb, wb, iters, tol):
    """one batch: B's box, gradient and normal matrix packed once; per iteration one grid_sample of A and five
    sums (the brightness offset taken out analytically: no second pass)"""
    torch, F = _torch()
    n = len(part)
    dev = As[part[0][0]].device
    H, W = As[part[0][0]].shape
    Bp = torch.zeros((n, hb, wb), device=dev)
    gx = torch.zeros((n, hb, wb), device=dev)
    gy = torch.zeros((n, hb, wb), device=dev)
    m0 = torch.zeros((n, hb, wb), device=dev)
    u0 = torch.zeros((n, wb), device=dev, dtype=torch.float64)
    v0 = torch.zeros((n, hb), device=dev, dtype=torch.float64)
    wid = torch.zeros(n, device=dev)
    hei = torch.zeros(n, device=dev)
    for i, (p, (x0, y0, x1, y1)) in enumerate(part):
        Bb = Bs[p][y0:y1, x0:x1]
        h, w = Bb.shape
        wid[i], hei[i] = w, h
        Bp[i, :h, :w] = Bb
        g_y, g_x = torch.gradient(Bb)          # as np.gradient: central inside, one-sided at the edges
        gx[i, :h, :w] = g_x
        gy[i, :h, :w] = g_y
        m0[i, :h, :w] = 1.0
        u0[i] = torch.arange(x0, x0 + wb, device=dev, dtype=torch.float64)
        v0[i] = torch.arange(y0, y0 + hb, device=dev, dtype=torch.float64)
    Ast = torch.stack([As[p] for p, _ in part])[:, None]
    d = torch.tensor(np.array([d_out[p] for p, _ in part]), device=dev, dtype=torch.float64)
    # the grid without the shift, normalised once (float64 -> float32: ~1e-4 px)
    gxn = (2 * u0 / (W - 1) - 1)
    gyn = (2 * v0 / (H - 1) - 1)
    base = torch.stack([gxn[:, None, :].expand(-1, hb, -1), gyn[:, :, None].expand(-1, -1, wb)], -1).float()
    sc = torch.tensor([2.0 / (W - 1), 2.0 / (H - 1)], device=dev, dtype=torch.float64)
    gx, gy = gx * m0, gy * m0
    # the normal matrix over the whole box, once: it holds as long as the box stays inside A (it does, but for
    # a step of more than the inset)
    c0 = m0.sum((1, 2)).double()
    sgx0, sgy0 = gx.sum((1, 2)).double(), gy.sum((1, 2)).double()
    h110 = (gx * gx).sum((1, 2)).double()
    h120 = (gx * gy).sum((1, 2)).double()
    h220 = (gy * gy).sum((1, 2)).double()
    colw = torch.arange(wb, device=dev)[None, :] < wid[:, None]
    rowh = torch.arange(hb, device=dev)[None, :] < hei[:, None]
    active = torch.ones(n, dtype=torch.bool, device=dev)
    failed = torch.zeros(n, dtype=torch.bool, device=dev)
    Hm = torch.zeros((n, 2, 2), device=dev, dtype=torch.float64)
    s2 = torch.full((n,), math.inf, device=dev, dtype=torch.float64)
    cnt = torch.zeros(n, device=dev, dtype=torch.float64)
    for _ in range(iters):
        # inside A along x and y separately (a translation): the mask is an outer product
        x = u0 + d[:, 0, None]
        y = v0 + d[:, 1, None]
        okxb = (x >= 0) & (x < W - 1)
        okyb = (y >= 0) & (y < H - 1)
        inside = bool(((okxb | ~colw).all(1) & (okyb | ~rowh).all(1)).all())
        grid = base + (d * sc).float()[:, None, None, :]
        a = F.grid_sample(Ast, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0]
        if inside:
            r = (a - Bp) * m0
            c_, sgx, sgy, h11, h12, h22 = c0, sgx0, sgy0, h110, h120, h220
        else:
            okf = m0 * okxb.float()[:, None, :] * okyb.float()[:, :, None]
            r = (a - Bp) * okf
            c_ = okf.sum((1, 2)).double()
            gxo, gyo = gx * okf, gy * okf
            sgx, sgy = gxo.sum((1, 2)).double(), gyo.sum((1, 2)).double()
            h11 = (gxo * gx).sum((1, 2)).double()
            h12 = (gxo * gy).sum((1, 2)).double()
            h22 = (gyo * gy).sum((1, 2)).double()
        sr = r.sum((1, 2)).double()
        mr = sr / c_.clamp(min=1)
        b1 = (gx * r).sum((1, 2)).double() - mr * sgx
        b2 = (gy * r).sum((1, 2)).double() - mr * sgy
        e2 = (r * r).sum((1, 2)).double() - c_ * mr * mr
        H_ = torch.stack([torch.stack([h11, h12], -1), torch.stack([h12, h22], -1)], -2)
        det = h11 * h22 - h12 * h12
        tr = h11 + h22
        disc = torch.sqrt(torch.clamp(tr * tr / 4 - det, min=0))
        l1, l2 = tr / 2 + disc, tr / 2 - disc
        bad = (c_ < 64) | (l2 <= 0) | (l1 / l2.clamp(min=1e-300) > 1e8)
        failed |= active & bad
        act = active & ~bad
        sx = (h22 * b1 - h12 * b2) / det.clamp(min=1e-300)
        sy = (h11 * b2 - h12 * b1) / det.clamp(min=1e-300)
        step = torch.where(act[:, None], torch.stack([sx, sy], -1), torch.zeros_like(d))
        d = d - step
        Hm = torch.where(act[:, None, None], H_, Hm)
        s2 = torch.where(act, e2 / c_.clamp(min=1), s2)
        cnt = torch.where(act, c_, cnt)
        active = act & (step.norm(dim=1) >= tol)
        if not bool(active.any()):
            break
    d_np, H_np, s2_np, c_np, f_np = d.cpu().numpy(), Hm.cpu().numpy(), s2.cpu().numpy(), cnt.cpu().numpy(), failed.cpu().numpy()
    for i, (p, _) in enumerate(part):
        used_out[p] = int(c_np[i])
        d_out[p] = d_np[i]
        if f_np[i]:
            continue
        cov_out[p] = s2_np[i] * np.linalg.inv(H_np[i]) * 9.0
        rms_out[p] = math.sqrt(max(s2_np[i], 0.0))


def quarters(As, Bs, ds, iters=6):
    """the refinement on four independent quarters of each overlap: the largest disagreement with d (px), per pair"""
    probs, owner = [], []
    for p, (A, B, d) in enumerate(zip(As, Bs, ds)):
        bx0, by0, bx1, by1 = overlap_box(A.shape, B.shape, d)
        if bx1 - bx0 < 48 or by1 - by0 < 48:
            continue
        mx, my = (bx0 + bx1) // 2, (by0 + by1) // 2
        for q in [(bx0, by0, mx, my), (mx, by0, bx1, my), (bx0, my, mx, by1), (mx, my, bx1, by1)]:
            probs.append((A, B, d, q))
            owner.append(p)
    spread = np.zeros(len(As))
    if not probs:
        return spread
    dq, cq, _, uq = lk([p[0] for p in probs], [p[1] for p in probs], [p[2] for p in probs],
                       boxes=[p[3] for p in probs], iters=iters)
    got = {}
    for k, p in enumerate(owner):
        if uq[k] > 200 and np.all(np.isfinite(dq[k])) and np.trace(cq[k]) < 1.0:
            got.setdefault(p, []).append(dq[k])
    for p, qs in got.items():
        if len(qs) >= 2:
            spread[p] = float(np.max(np.hypot(*(np.array(qs) - np.asarray(ds[p], float)).T)))
    return spread


# --- patches (keypoint tracks)

def patch_offsets(r, dev):
    torch, _ = _torch()
    k = torch.arange(-r, r + 1, device=dev, dtype=torch.float64)
    oy, ox = torch.meshgrid(k, k, indexing="ij")
    return ox.reshape(-1), oy.reshape(-1)


def sample_points(I, x, y):
    """bilinear samples of one image at float64 points x, y (any shape); and whether each is inside"""
    torch, F = _torch()
    H, W = I.shape
    grid = torch.stack([(2 * x / (W - 1) - 1).float(), (2 * y / (H - 1) - 1).float()], -1)
    sh = grid.shape[:-1]
    v = F.grid_sample(I[None, None], grid.reshape(1, 1, -1, 2), mode="bilinear", padding_mode="zeros",
                      align_corners=True).reshape(sh)
    ok = (x >= 0) & (x < W - 1) & (y >= 0) & (y < H - 1)
    return v, ok


def templates(I, pts, r=7):
    """patches of image I round integer-ish points (n, 2): the template, its gradient, its 2x2 normal matrix"""
    torch, _ = _torch()
    dev = I.device
    p = torch.as_tensor(np.asarray(pts, float), device=dev, dtype=torch.float64)
    ox, oy = patch_offsets(r + 1, dev)
    k = 2 * r + 3
    v, ok = sample_points(I, p[:, 0, None] + ox[None], p[:, 1, None] + oy[None])
    v = v.reshape(-1, k, k)
    okp = ok.reshape(-1, k, k).all(dim=(1, 2))
    T = v[:, 1:-1, 1:-1]
    gx = (v[:, 1:-1, 2:] - v[:, 1:-1, :-2]) / 2
    gy = (v[:, 2:, 1:-1] - v[:, :-2, 1:-1]) / 2
    T = T.reshape(len(p), -1)
    gx, gy = gx.reshape(len(p), -1), gy.reshape(len(p), -1)
    return T, gx, gy, okp


def patch_lk(I, T, gx, gy, p0, r=7, iters=12, tol=1e-3):
    """where each template (n patches of (2r+1)^2) is in image I, from p0 (n, 2): inverse-compositional
    translation with a brightness offset. Returns p (n, 2) float64 numpy, ncc (n,), ok (n,)."""
    torch, _ = _torch()
    dev = I.device
    n = T.shape[0]
    p = torch.as_tensor(np.asarray(p0, float), device=dev, dtype=torch.float64).clone()
    if n == 0:
        return p.cpu().numpy(), np.zeros(0), np.zeros(0, bool)
    ox, oy = patch_offsets(r, dev)
    gxc = gx - gx.mean(1, keepdim=True)
    gyc = gy - gy.mean(1, keepdim=True)
    h11 = (gxc * gxc).sum(1).double()
    h12 = (gxc * gyc).sum(1).double()
    h22 = (gyc * gyc).sum(1).double()
    det = h11 * h22 - h12 * h12
    good = det > 1e-12 * (h11 + h22).clamp(min=1e-30) ** 2
    inside = torch.ones(n, dtype=torch.bool, device=dev)
    for _ in range(iters):
        v, ok = sample_points(I, p[:, 0, None] + ox[None], p[:, 1, None] + oy[None])
        inside = ok.all(1)
        e = v - T
        e = e - e.mean(1, keepdim=True)
        b1 = (gxc * e).sum(1).double()
        b2 = (gyc * e).sum(1).double()
        sx = (h22 * b1 - h12 * b2) / det.clamp(min=1e-300)
        sy = (h11 * b2 - h12 * b1) / det.clamp(min=1e-300)
        st = torch.stack([sx, sy], -1)
        st[~(good & inside)] = 0
        p = p - st
        if float(st.norm(dim=1).max()) < tol:
            break
    v, ok = sample_points(I, p[:, 0, None] + ox[None], p[:, 1, None] + oy[None])
    a = v - v.mean(1, keepdim=True)
    t = T - T.mean(1, keepdim=True)
    ncc = (a * t).sum(1) / torch.sqrt((a * a).sum(1) * (t * t).sum(1)).clamp(min=1e-30)
    return p.cpu().numpy(), ncc.cpu().numpy(), (good & ok.all(1)).cpu().numpy()


def fine_ratio(A, B, d) -> float:
    """B's finest detail over its overlap with A against A's over the same place (defocus, a moved frame):
    the variance of the Laplacian, band-passed images, integer shift (as online._fine_ratio)"""
    x0, y0, x1, y1 = overlap_box(A.shape, B.shape, d, inset=4)
    if x1 - x0 < 32 or y1 - y0 < 32:
        return 1.0
    ix, iy = int(round(d[0])), int(round(d[1]))
    b = B[y0:y1, x0:x1]
    a = A[y0 + iy:y1 + iy, x0 + ix:x1 + ix]
    if a.shape != b.shape:
        return 1.0
    f = lambda v: (v[1:-1, 1:-1] * 4 - v[:-2, 1:-1] - v[2:, 1:-1] - v[1:-1, :-2] - v[1:-1, 2:]).var()
    return float(f(b) / f(a).clamp(min=1e-12))
