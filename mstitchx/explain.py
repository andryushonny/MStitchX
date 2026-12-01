"""Why two frames were put where they are: one picture per pair.

    top     frame A | frame B, every correspondence XFeat + LighterGlue found between them as a line: green - it
            agrees with the measured shift (within 1.5 px), red - it does not (an outlier the vote left out);
            yellow boxes: the overlap at the measured shift
    bottom  the overlap put together at the measured shift: A and B in a checkerboard (a seam error would break
            every line crossing a square's edge), and |A - B| after the shift (dark: they agree)
    text    the three measurements of the shift (phase correlation + Gauss-Newton on the whole overlap, the
            network's vote, the four quarters' spread), NCC and how far above chance, the verdict

    mstitchx explain REC --pair A B [--matcher neural] --out pair.png
    mstitchx explain REC --worst 30 --run RUN --out DIR     (the pairs the graph liked least, with index.html)"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .match.base import sample


def _grey8(img, lut):
    lo, hi = lut
    return np.clip((img - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)


def picture(A, B, d, m, corr=None, title="", inlier_px=1.5):
    """A, B: grey frames (flat-fielded); d: b(u) = a(u + d) in px; m: the Match; corr: (pa, pb, members)"""
    from PIL import Image, ImageDraw
    h, w = A.shape
    lut = np.percentile(np.concatenate([A[::4, ::4].ravel(), B[::4, ::4].ravel()]), [0.5, 99.8])
    gap = 16
    W = 2 * w + gap
    top = Image.new("RGB", (W, h), (20, 20, 20))
    top.paste(Image.fromarray(_grey8(A, lut)).convert("RGB"), (0, 0))
    top.paste(Image.fromarray(_grey8(B, lut)).convert("RGB"), (w + gap, 0))
    dr = ImageDraw.Draw(top)
    d = np.asarray(d, float)
    # the overlap: in A at u + d for B's u inside A
    x0, y0 = max(0, d[0]), max(0, d[1])
    x1, y1 = min(w - 1, w - 1 + d[0]), min(h - 1, h - 1 + d[1])
    if x1 > x0 and y1 > y0:
        dr.rectangle([x0, y0, x1, y1], outline=(255, 210, 0), width=2)
        dr.rectangle([x0 - d[0] + w + gap, y0 - d[1], x1 - d[0] + w + gap, y1 - d[1]], outline=(255, 210, 0), width=2)
    n_in = n_out = 0
    if corr is not None:
        pa, pb, mem = corr
        agree = np.hypot(*((pa - pb) - d).T) <= inlier_px
        # readable: at most 300 green and 100 red, red drawn first (green on top)
        red, green = np.flatnonzero(~agree), np.flatnonzero(agree)
        red = red[::max(1, len(red) // 100)]
        green = green[::max(1, len(green) // 300)]
        for k in np.r_[red, green]:
            col = (40, 230, 70) if agree[k] else (230, 50, 50)
            dr.line([pa[k][0], pa[k][1], pb[k][0] + w + gap, pb[k][1]], fill=col, width=1)
            for (x, y) in ((pa[k][0], pa[k][1]), (pb[k][0] + w + gap, pb[k][1])):
                dr.ellipse([x - 2, y - 2, x + 2, y + 2], outline=col)
        n_in, n_out = int(agree.sum()), int((~agree).sum())
    # bottom: the overlap assembled at d
    bx0, by0, bx1, by1 = int(np.ceil(max(0, -d[0]))), int(np.ceil(max(0, -d[1]))), int(min(w - 1, w - 1 - d[0])), int(min(h - 1, h - 1 - d[1]))
    vv, uu = np.mgrid[by0:by1, bx0:bx1].astype(np.float64)
    a, ok = sample(A, uu + d[0], vv + d[1])
    b = B[by0:by1, bx0:bx1]
    sq = max(16, min(b.shape) // 8)
    chk = ((uu // sq + vv // sq) % 2).astype(bool)
    comp = np.where(chk, a, b)
    diff = np.abs(a - b) * ok
    bot_h = by1 - by0
    bottom = Image.new("RGB", (W, max(bot_h, 1)), (20, 20, 20))
    bottom.paste(Image.fromarray(_grey8(comp, lut)).convert("RGB"), (0, 0))
    dn = np.clip(diff / max(lut[1] - lut[0], 1e-9) * 4 * 255, 0, 255).astype(np.uint8)
    hot = np.dstack([dn, (dn * 0.4).astype(np.uint8), np.zeros_like(dn)])
    bottom.paste(Image.fromarray(hot), (w + gap, 0))
    # text
    lines = [title,
             f"phase correlation + Gauss-Newton (whole overlap): d = ({d[0]:.3f}, {d[1]:.3f}) px, "
             f"+-{np.sqrt(np.trace(m.cov)):.3f} px; NCC {m.ncc:.3f} ({m.diag.get('ncc_sigma', '?')} sigma above chance)",
             f"four quarters agree within {m.spread_px:.3f} px",
             (f"XFeat + LighterGlue: {n_in + n_out} correspondences, {n_in} agree (green), {n_out} do not (red); "
              f"network's own shift {m.diag.get('network_d', '-')}" if corr is not None else "network: not asked"),
             f"verdict: {'ACCEPTED' if m.ok else 'REJECTED'} {m.why}".strip(),
             "bottom left: A and B as a checkerboard at d (lines must run on across the squares); right: |A - B| after the shift"]
    th = 18 * len(lines) + 10
    txt = Image.new("RGB", (W, th), (0, 0, 0))
    td = ImageDraw.Draw(txt)
    for i, l in enumerate(lines):
        td.text((8, 6 + 18 * i), l, fill=(255, 255, 255) if i else (255, 210, 0))
    out = Image.new("RGB", (W, th + h + 8 + bottom.height), (0, 0, 0))
    out.paste(txt, (0, 0))
    out.paste(top, (0, th))
    out.paste(bottom, (0, th + h + 8))
    return out


def explain_pairs(rec_dir, pairs, matcher="neural", out=None, profile=None):
    from .match import get
    from .record import Recording
    rec = Recording.open(rec_dir, profile)
    M = np.asarray(rec.session["camera"]["matrix"], float)
    Minv = np.linalg.inv(M)
    by = {f.id: f for f in rec.frames}
    m = get(matcher)
    m.keep_corr = True
    out = Path(out)
    flat = None
    outs = []
    for ka, kb in pairs:
        A = by[ka].image(keep=False).astype(np.float32)
        B = by[kb].image(keep=False).astype(np.float32)
        m.add_frame(ka, A)
        m.add_frame(kb, B)
        prior = Minv @ (np.asarray(by[kb].meta["xyz_um"][:2], float) - np.asarray(by[ka].meta["xyz_um"][:2], float))
        sig = rec.session.get("stage", {}).get("reported_sigma_um", 1.5)
        rad = (4 * sig + 6.0) / float(np.sqrt(abs(np.linalg.det(M))))
        (_, _, mt, _), = m.match_many([(ka, kb, "pair", prior, rad)])
        img = picture(A, B, mt.d, mt, m.corr.get((ka, kb)), title=f"frames {ka} -> {kb}  ({m.name})")
        p = out if len(pairs) == 1 and out.suffix == ".png" else out / f"pair_{ka}_{kb}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        img.save(p)
        outs.append((p, mt))
    return outs


def report(stitcher, out, n: int = 24):
    """At the end of a stitch: pictures of the pairs most worth a look (rejected across rows, doubtful, the
    largest residuals among the accepted) and an index.html to page through them, worst first."""
    from html import escape
    g = stitcher.graph
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pick = sorted(g.edges, key=lambda e: (e.state == "ok", -(e.resid_px if np.isfinite(e.resid_px) else 0.0)))
    pick = [e for e in pick if e.state != "ok" or (np.isfinite(e.resid_px) and e.resid_px > 0.05)][:n]
    m = stitcher.matcher
    rows = []
    if hasattr(m, "keep_corr"):
        m.keep_corr = True
    for e in pick:
        ka, kb = g.nodes[e.a].key, g.nodes[e.b].key
        try:
            A, B = stitcher._grey(ka), stitcher._grey(kb)
            A = A.cpu().numpy() if hasattr(A, "cpu") else A          # the picture is drawn on the CPU
            B = B.cpu().numpy() if hasattr(B, "cpu") else B
            prior = stitcher.Minv @ (g.nodes[e.b].x - g.nodes[e.a].x)
            rad = stitcher.radius_px
            if hasattr(m, "match_many"):
                m.add_frame(ka, A)
                m.add_frame(kb, B)
                (_, _, mt, _), = m.match_many([(ka, kb, e.kind, prior, rad)])
                corr = m.corr.get((ka, kb))
            else:
                mt, corr = m.match(A, B, prior, rad), None
            img = picture(A, B, mt.d, mt, corr, title=f"frames {ka} -> {kb} ({e.kind}): in the graph {e.state}"
                                                     f"{', ' + e.why if e.why else ''}; residual {e.resid_px:.3f} px")
            name = f"pair_{ka}_{kb}.png"
            img.save(out / name)
            rows.append((name, ka, kb, e))
        except Exception as ex:                         # a picture that cannot be made never stops a stitch
            rows.append((None, ka, kb, e, f"{type(ex).__name__}: {ex}"))
    if hasattr(m, "keep_corr"):
        m.keep_corr = False
        m.corr.clear()
    h = ["<!doctype html><meta charset=utf-8><title>MStitchX: pairs worth a look</title>",
         "<style>body{background:#111;color:#ddd;font:13px monospace}img{max-width:100%;border:1px solid #333}</style>",
         "<h2>Pairs worth a look, worst first</h2><p>green lines: network correspondences that agree with the measured "
         "shift; red: that do not. Bottom: the overlap at the shift as a checkerboard, and |A - B|.</p>"]
    for r in rows:
        name, ka, kb, e = r[:4]
        h.append(f"<h3>{ka} &rarr; {kb}: {escape(e.kind)}, {escape(e.state)} {escape(e.why or '')}</h3>")
        h.append(f"<img src='{name}'>" if name else f"<p>no picture: {escape(r[4])}</p>")
    (out / "index.html").write_text("\n".join(h))
    return out
