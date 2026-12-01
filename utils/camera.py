"""Camera estimation for videos without a camera JSON: Depth Anything 3, or VGGT-mu fine-tuned on egocentric video (`method="vggtmu"`)."""

import contextlib
import io
import os
from functools import lru_cache

os.environ.setdefault("DA3_LOG_LEVEL", "ERROR")  # Depth Anything 3 logs every step at INFO; read when it is imported

import numpy as np  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

from utils.io import CHECKPOINTS, checkpoint  # noqa: E402

REPO = "depth-anything/DA3-GIANT-1.1"
FRAMES = 32  # frames spread across the video that the estimate uses
PROCESS_RES = 504  # Depth Anything 3 processing resolution


@lru_cache(maxsize=1)
def load_estimator():
    """Depth Anything 3 on CUDA, downloaded into checkpoints/da3/ on first use (cached; `load_estimator.cache_clear()` frees it)."""
    from depth_anything_3.api import DepthAnything3
    path = CHECKPOINTS / "da3" / REPO.split("/")[1]
    if not (path / "model.safetensors").is_file():
        snapshot_download(REPO, local_dir=path)
    with contextlib.redirect_stdout(io.StringIO()):  # it prints where it loads the weights from
        model = DepthAnything3.from_pretrained(str(path))
    return model.to("cuda").eval()


@lru_cache(maxsize=1)
def load_vggtmu():
    """VGGT-mu (github.com/davnords/vggt-mu) with egocentric weights, downloaded into checkpoints/vggtmu/ on first use (cached)."""
    from vggtmu import VGGTMu
    return VGGTMu.from_pretrained(str(checkpoint("vggtmu/vggtmu.pt"))).to("cuda").eval()


def estimate_camera_vggtmu(video, fps, res=256):
    """Like estimate_camera, with VGGT-mu at a 256-pixel long side: one K for the whole video (median focal of the FRAMES frames, principal
    point at the centre) and those frames' world-to-camera extrinsics with metric translation."""
    n, height, width = video.shape[:3]
    model = load_vggtmu()
    index = np.unique(np.linspace(0, n - 1, min(FRAMES, n)).round().astype(int))
    s = res / max(height, width)
    h, w = round(height * s / 16) * 16, round(width * s / 16) * 16
    with torch.inference_mode():
        x = torch.from_numpy(video[index]).cuda().permute(0, 3, 1, 2).float() / 255.0
        x = torch.nn.functional.interpolate(x, size=(h, w), mode="bicubic", antialias=True).clamp(0, 1)
        pred = model.predict(x[None])
    k = pred["intrinsics"][0].double().cpu().numpy()
    K = np.zeros((n, 3, 3))
    K[:, 0, 0], K[:, 1, 1] = np.median(k[:, 0, 0]) * width / w, np.median(k[:, 1, 1]) * height / h
    K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = (width - 1) / 2, (height - 1) / 2, 1.0
    E = np.full((n, 4, 4), np.nan)
    E[index] = np.eye(4)
    E[index, :3] = pred["extrinsics"][0].double().cpu().numpy()
    E[index, :3, 3] *= float(pred["scale"].reshape(-1)[0])
    return dict(K=K, E=E, source_frame_ids=np.arange(n), fps=float(fps), size=(width, height))


def estimate_camera(video, fps, method="da3"):
    """Per-frame pinhole intrinsics K [T, 3, 3] of a video [T, H, W, 3] (estimated on FRAMES frames spread across it, mapped to the video
    size and interpolated linearly in time to every frame) and those frames' world-to-camera extrinsics (translation up to scale; NaN on
    the other frames), as a camera dict for utils.io.save_camera. `method="vggtmu"`: estimate_camera_vggtmu (about 0.1 s instead of 1 s)."""
    if method == "vggtmu":
        return estimate_camera_vggtmu(video, fps)
    n, height, width = video.shape[:3]
    model = load_estimator()
    index = np.unique(np.linspace(0, n - 1, min(FRAMES, n)).round().astype(int))
    with torch.inference_mode():
        pred = model.inference(list(video[index]), process_res=PROCESS_RES)
    torch.cuda.empty_cache()
    h, w = pred.depth.shape[1:]
    k = np.asarray(pred.intrinsics, np.float64)
    sx, sy = width / w, height / h
    sampled = (k[:, 0, 0] * sx, k[:, 1, 1] * sy, (k[:, 0, 2] + 0.5) * sx - 0.5, (k[:, 1, 2] + 0.5) * sy - 0.5)
    fx, fy, cx, cy = (np.interp(np.arange(n), index, v) for v in sampled)
    K = np.zeros((n, 3, 3))
    K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = fx, fy, cx, cy, 1.0
    E = np.full((n, 4, 4), np.nan)
    E[index] = np.eye(4)
    E[index, :3] = np.asarray(pred.extrinsics, np.float64)[:, :3]
    return dict(K=K, E=E, source_frame_ids=np.arange(n), fps=float(fps), size=(width, height))
