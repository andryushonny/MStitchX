# MStitchX

Continuous microscope scanning with live stitching, built for measurement: lengths, angles and distances on the
panorama must be those of the sample (the panorama goes under an e-beam lithography drawing).

A frame's place comes from the pictures: each frame is matched against every frame that overlaps it (along the
row, across rows, earlier passes), and all places are solved together in one robust XY pose graph with the
stage's own readings as a weak prior and the stage's backlash on each axis as unknowns of their own.

The stitching is neural and runs on the graphics card (CUDA, through torch): XFeat finds keypoints once per frame,
LighterGlue matches a new frame with all its partners in one batch, and a batched sub-pixel refinement (phase
correlation + Gauss-Newton on the full overlap, on the card) measures each pair; keypoints chained through time
become tracks - one physical point seen in many frames, (x, y, t) - that join the solve as landmarks. As many
partners per frame as fit in the time until the next frame keep the card busy. Every place can be
refined later; the preview is always redrawn from the original frames, one frame per pixel, so nothing is
resampled twice, doubled or smeared.

Works with [MControl](https://github.com/andryushonny/MControl) (which owns the stage and the camera): JSON lines
both ways over stdin/stdout (`mstitchx serve`, see `mstitchx/protocol.py`). MStitchX asks (reshoot a region,
repeat a row, change exposure, pause); MControl decides and does.

Design, hardware facts, model choice and the benchmark plan: [docs/DESIGN.md](docs/DESIGN.md).

## Quick start

```
pip install -e .                 # numpy + pillow: the classical matcher (CPU), the graph, the preview
pip install torch --index-url https://download.pytorch.org/whl/cu126   # torch for the graphics card
pip install -e .[neural]         # + kornia, tqdm: XFeat + LighterGlue

mstitchx gpu                                  # the card, and what one frame costs on it, step by step
mstitchx sim rec --area 0 0 160 50            # a simulated snake scan with its truth
mstitchx run rec --out out                    # replay -> stitch (neural, on the card) -> panorama + report
mstitchx slice rec out --region 20 0 80 40 --out xyt   # the scan as a volume (x, y, t)
python -m mstitchx.bench rec neural pc-gpu pc # the same recording through several matchers
mstitchx run C:\...\scans\<selection> --out out   # a scan MControl already made (r000_c000.npy + .json + profile.json)
mstitchx to-mcontrol rec scan && python -m mstitch stitch scan --profile scan/profile.json --mode quality --out ms
mstitchx compare rec --scan scan --mstitch ms --mstitchx out   # MStitch and MStitchX against the truth
mstitchx explain rec --pair 5 6 --out pair.png     # why two frames were put where they are (green lines)
mstitchx repeat runA runB                          # two scans of one place: how far they disagree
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
| `match/` | one interface and the acceptance rules: `PhaseCorr` (CPU baseline, MIST/ASHLAR-style); `get("neural" / "pc-gpu" / "pc")` |
| `gpu/` | the card: frame store (VRAM budget), batched phase correlation / NCC / Gauss-Newton / patches, XFeat + LighterGlue, tracks, `mstitchx gpu` benchmark |
| `graph.py` | the XY pose graph: robust (Cauchy) least squares, stage prior, backlash per axis, keypoint tracks as landmarks, rejections, islands; solved on the card when there is one |
| `objects.py` | objects (crosses, crystals, dirt) per frame; one registry; each object drawn whole from the frame that sees it best |
| `crosses.py` | the crosses' detector (from MStitch 0.9) and lattice: crosses hold the frames, one in five held out to measure the map |
| `live.py` | the live camera placed on a map: MControl draws the camera's rectangle where the picture is |
| `explain.py`, `repeat.py` | pictures of the pairs worth a look; two scans of one place compared |
| `slice.py` | the (x, y, t) volume: frames flowing in over their neighbours in time, x-t / y-t cuts, the frames' disagreement map |
| `online.py` | the live loop: flat field, pairs, incremental solve, preview, flags for reshoot |
| `canvas.py` | tiled panorama, provenance of every pixel, MStitch-compatible map for MControl |
| `report.py` | accuracy against truth / control points, residuals, flags |
| `protocol.py` | MControl's channel |
