"""The graphics card path (CUDA through torch): frames, features, matching and the solve on the GPU.

    store.py    frames on the card: uploaded once (pinned memory, asynchronous), band-passed there by FFT, kept
                while the VRAM budget allows (least recently used out; read back from the recording when needed)
    measure.py  phase correlation, NCC and the sub-pixel Gauss-Newton refinement for many pairs at once (one
                batched FFT, one grid_sample per iteration), and the same for thousands of small patches
    neural.py   XFeat once per frame (keypoints, descriptors kept), LighterGlue per pair (mixed precision), the
                translation voted on the card; matched keypoints chained through time into tracks
    engine.py   the matcher the live loop calls once per frame: neural finds, the batched refinement measures

Without CUDA everything runs on the CPU through the same code (slower): a result never depends on the device.
"""
from __future__ import annotations

import os


def torch_or_none():
    try:
        import torch
        return torch
    except Exception:
        return None


def device(pref: str | None = None):
    import torch
    pref = pref or os.environ.get("MSTITCHX_DEVICE")
    if pref:
        return torch.device(pref)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup(dev) -> None:
    """the card at full speed: cuDNN picks the fastest kernels for our (fixed) frame size; TF32 where it does
    not touch a measurement (the networks); the measurements themselves stay in float32 / float64"""
    import torch
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def info(dev) -> dict:
    import torch
    if dev.type != "cuda":
        return {"device": "cpu", "threads": torch.get_num_threads()}
    free, total = torch.cuda.mem_get_info(dev)
    p = torch.cuda.get_device_properties(dev)
    return {"device": p.name, "vram_gb": round(total / 2 ** 30, 2), "free_gb": round(free / 2 ** 30, 2),
            "sm": f"{p.major}.{p.minor}", "multiprocessors": p.multi_processor_count, "torch": torch.__version__,
            "cuda": torch.version.cuda}


def budget(dev, share: float = 0.55) -> int:
    """bytes the frame store may take: a share of what is free now (the networks and the batches need the rest)"""
    import torch
    if dev.type != "cuda":
        return int(float(os.environ.get("MSTITCHX_CPU_STORE_GB", "4")) * 2 ** 30)
    # two stitches may share the card (MControl runs one on the card while the other is on the processor):
    # MSTITCHX_VRAM_SHARE then gives each its part
    share = float(os.environ.get("MSTITCHX_VRAM_SHARE", share))
    free, _ = torch.cuda.mem_get_info(dev)
    return int(free * share)
