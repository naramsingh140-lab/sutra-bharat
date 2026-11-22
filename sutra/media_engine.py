"""Vision (Photo/Graphics) and Video AI Processing Engine for Sutra."""

import os
from typing import List, Optional
import numpy as np
try:
    import cv2
except ImportError:
    cv2 = None
from PIL import Image
from .ai_engine import Tensor


def photo_lo(path: str, size: Optional[List[int]] = None) -> Tensor:
    """Load an image as a normalized (1, C, H, W) Tensor in [0, 1]."""
    img = Image.open(path).convert("RGB")
    if size is not None and len(size) == 2:
        img = img.resize((int(size[0]), int(size[1])))
    arr = np.asarray(img, dtype=np.float64) / 255.0  # (H, W, C)
    chw = np.transpose(arr, (2, 0, 1))[None, ...]   # (1, C, H, W)
    return Tensor(chw, requires_grad=False)


def photo_bachao(tensor: Tensor, path: str) -> str:
    """Save a (1, C, H, W) or (C, H, W) Tensor back to an image file."""
    arr = tensor.data if isinstance(tensor, Tensor) else np.array(tensor, dtype=np.float64)
    if arr.ndim not in (2, 3, 4):
        raise ValueError(f'photo_bachao expects 2D/3D/4D image tensor, got {arr.ndim}D')
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    arr = np.clip(arr * 255.0 if (arr.min() >= 0.0 and arr.max() <= 1.0) else np.clip(arr, 0, 255), 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)
    return path


def photo_badlo(tensor: Tensor, size: Optional[List[int]] = None, gray: bool = False, flip_h: bool = False, layout: str = "auto") -> Tensor:
    arr = (tensor.data if isinstance(tensor, Tensor) else np.array(tensor, dtype=np.float64)).copy()
    if arr.ndim == 2:
        hwc = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 4:
        arr = arr[0]
        hwc = np.transpose(arr, (1, 2, 0))
    elif arr.ndim == 3:
        if layout == "hwc" or (layout == "auto" and arr.shape[2] in (1, 3, 4) and arr.shape[0] not in (1, 3, 4)):
            hwc = arr
            if hwc.shape[2] == 1:
                hwc = np.repeat(hwc, 3, axis=2)
        else:
            hwc = np.transpose(arr, (1, 2, 0))
    else:
        raise ValueError(f"photo_badlo expects 2D/3D/4D image tensor, got {arr.ndim}D")
    if flip_h:
        hwc = np.fliplr(hwc)
    if size is not None and len(size) == 2:
        if int(size[0]) <= 0 or int(size[1]) <= 0:
            raise ValueError('photo_badlo size must be positive')
        hwc = cv2.resize(hwc, (int(size[0]), int(size[1])))
    if gray:
        g = np.mean(hwc, axis=2, keepdims=True)
        hwc = np.repeat(g, 3, axis=2)
    return Tensor(np.transpose(hwc, (2, 0, 1))[None, ...], requires_grad=False)


def graphic_banao(width: int = 64, height: int = 64, pattern: str = "gradient") -> Tensor:
    """Generate a synthetic (1, 3, H, W) graphic Tensor."""
    w, h = int(width), int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"Width and height must be positive, got {w}x{h}")
    img = np.zeros((h, w, 3), dtype=np.float64)
    if pattern == "gradient":
        xs = np.linspace(0.0, 1.0, w)[None, :]
        ys = np.linspace(0.0, 1.0, h)[:, None]
        img[:, :, 0] = xs
        img[:, :, 1] = ys
        img[:, :, 2] = 0.5
    elif pattern == "circle":
        yy, xx = np.ogrid[:h, :w]
        mask = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) <= (min(w, h) * 0.35) ** 2
        img[mask] = [0.2, 0.8, 0.9]
    elif pattern == "checker":
        yy, xx = np.indices((h, w))
        mask = ((xx // 8 + yy // 8) % 2) == 0
        img[mask] = [0.9, 0.9, 0.9]
    else:
        raise ValueError(f"Unknown graphic pattern: {pattern}")
    return Tensor(np.transpose(img, (2, 0, 1))[None, ...], requires_grad=False)


def _require_cv2():
    if cv2 is None:
        raise ImportError("Video AI ke liye 'pip install opencv-python' chalayein.")

def video_se_frames(path: str, max_frames: int = 16, size: Optional[List[int]] = None) -> Tensor:
    """Extract frames from a video file into a (N, C, H, W) Tensor."""
    import os
    if not os.path.exists(path):
        raise FileNotFoundError(f"Video file not found: {path}")
    _require_cv2()
    cap = cv2.VideoCapture(path)
    frames = []
    try:
        while len(frames) < int(max_frames):
            ret, frame = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if size is not None and len(size) == 2:
                rgb = cv2.resize(rgb, (int(size[0]), int(size[1])))
            frames.append(np.transpose(rgb.astype(np.float64) / 255.0, (2, 0, 1)))
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"Could not read frames from video: {path}")
    return Tensor(np.stack(frames, axis=0), requires_grad=False)


def frames_se_video(frames_tensor: Tensor, out_path: str, fps: int = 12) -> str:
    """Save a (N, C, H, W) Tensor to an MP4 video file."""
    arr = frames_tensor.data if isinstance(frames_tensor, Tensor) else np.array(frames_tensor, dtype=np.float64)
    if arr.ndim != 4 or arr.shape[0] == 0:
        raise ValueError('frames_se_video requires non-empty 4D (N, C, H, W) tensor')
    if float(fps) <= 0:
        raise ValueError('fps must be > 0')
    N, C, H, W = arr.shape
    if C not in (1, 3):
        raise ValueError(f"frames_se_video expects 1 or 3 channels, got {C}")
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    _require_cv2()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, float(fps), (W, H))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"VideoWriter could not open output file: {out_path}")
    try:
        for i in range(N):
            hwc = np.transpose(arr[i], (1, 2, 0))
            if hwc.shape[-1] == 1:
                hwc = np.repeat(hwc, 3, axis=-1)
            u8 = np.clip(hwc * 255.0 if hwc.max() <= 1.0 else hwc, 0, 255).astype(np.uint8)
            writer.write(cv2.cvtColor(u8, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        raise RuntimeError(f"Video file was not written properly: {out_path}")
    return out_path
