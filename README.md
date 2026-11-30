# MStitchX

Continuous microscope scanning with live stitching, built for measurement: lengths, angles and distances on the
panorama must be those of the sample (the panorama goes under an e-beam lithography drawing).

A frame's place comes from the pictures: each keyframe is matched against its neighbours along the row, across
rows and on earlier passes, and all places are solved together in one robust XY pose graph with the stage's own
readings as a weak prior (and the stage's backlash on X- rows as an unknown of its own). Every place can be
refined later; the preview is always redrawn from the original frames, one frame per pixel, so nothing is
resampled twice, doubled or smeared.

Works with [MControl](https://github.com/andryushonny/MControl) (which owns the stage and the camera): JSON lines
both ways over stdin/stdout (`mstitchx serve`, see `mstitchx/protocol.py`). MStitchX asks (reshoot a region,
repeat a row, change exposure, pause); MControl decides and does.

Design, hardware facts, model choice and the benchmark plan: [docs/DESIGN.md](docs/DESIGN.md).

## Quick start

```
pip install -e .                 # numpy + pillow: the classical matcher, the graph, the preview
pip install -e .[neural]         # + torch, kornia: XFeat + LighterGlue (GPU when there is one)

mstitchx sim rec --area 0 0 160 50          # a simulated snake scan with its truth
mstitchx run rec --out out --matcher pc     # replay -> stitch -> panorama (out/map) + report
python -m mstitchx.bench rec pc xfeat       # the same recording through several matchers
mstitchx budget --fov 57 43 --umpp 0.044 --exp-ms 20 --fps 30   # what a continuous row asks of the hardware
```

For XFeat without network at run time: clone `verlab/accelerated_features` and set
`MSTITCHX_XFEAT=path/to/accelerated_features` (its `weights/` are used).

## Layout

| module | what |
|---|---|
| `record.py` | frames (`.npy`) + metadata (`frames.jsonl`), stage telemetry, events: enough to process again |
| `sim.py` | simulated sample (crosses, crystals, periodic patch, bare substrate), stage (repeatability, backlash, drift, no encoder), camera |
| `plan.py` | snake paths on the motor grid, continuous-scan limits (smear, spacing) |
| `match/` | one interface: `PhaseCorr` (baseline, MIST/ASHLAR-style), `XFeatLG` (XFeat + LighterGlue / XFeat*), both ending in the same full-overlap refinement |
| `graph.py` | the XY pose graph: robust (Cauchy) least squares, stage prior, backlash, rejections, islands |
| `online.py` | the live loop: flat field, pairs, incremental solve, preview, flags for reshoot |
| `canvas.py` | tiled panorama, provenance of every pixel, MStitch-compatible map for MControl |
| `report.py` | accuracy against truth / control points, residuals, flags |
| `protocol.py` | MControl's channel |
