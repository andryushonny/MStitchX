"""MStitchX: continuous microscope scanning with live stitching, built for measurement.

A frame's place comes from the pictures (matched against its neighbours along the row, across rows and on
earlier passes) held together in one robust least-squares graph with the stage's own readings as a weak prior;
every place can be refined later, and the preview is always redrawn from the original frames.

Modules: record (frames + telemetry on disk), sim (a simulated stage, camera and sample), plan (snake paths,
speed limits), match (phase correlation; XFeat + LighterGlue), graph (the XY pose graph), canvas (tiled
preview), online (the live loop), report (accuracy against truth or control points), protocol (talking to
MControl both ways)."""
__version__ = "0.3.6"
