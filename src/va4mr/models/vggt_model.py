"""VGGT adapter (needs the ``[model]`` extra; a CUDA GPU in practice).

Reference: https://github.com/facebookresearch/vggt

Notes:
- Images are preprocessed in memory exactly like ``load_and_preprocess_images(mode="crop")``
  (PIL bicubic resize to width 518, height rounded to a multiple of 14, centre crop
  if taller than 518), so perturbed images never need to be written to disk.
- VGGT returns world-to-camera extrinsics (OpenCV) with the first view at the origin,
  and depth/points up to a common scale.
- VGGT's intrinsics put the principal point at exactly (W/2, H/2). They are kept as
  returned, because that is the convention the depth and point heads were trained with.
- Confidences are ``1 + exp(x)`` (``expp1`` activation), always > 1.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from ..data.groups import GroupData
from ..geometry import to_homogeneous
from ..image_ops import ImageTransform, vggt_crop_transform
from .base import GeometryModel, Prediction


def preprocess_images(images: list[np.ndarray], target: int = 518) -> tuple[np.ndarray, ImageTransform]:
    """uint8 RGB images (all the same size) -> float32 array (S, 3, H, W) in [0, 1]."""
    shapes = {img.shape for img in images}
    if len(shapes) != 1:
        raise ValueError(f"all images in a group must have the same size, got {shapes}")
    H0, W0 = images[0].shape[:2]
    tf = vggt_crop_transform(W0, H0, target=target)
    arr = np.stack([tf.apply_image(img) for img in images]).astype(np.float32) / 255.0
    return arr.transpose(0, 3, 1, 2), tf


def default_dtype(device: str) -> torch.dtype:
    if not device.startswith("cuda"):
        return torch.float32
    # bfloat16 needs Ampere (compute capability 8.0) or newer
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


class VGGTModel(GeometryModel):
    name = "vggt"

    def __init__(self, checkpoint: str = "facebook/VGGT-1B", device: str | None = None, dtype: torch.dtype | None = None):
        from vggt.models.vggt import VGGT

        self.checkpoint = checkpoint
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or default_dtype(self.device)
        self.model = VGGT.from_pretrained(checkpoint).to(self.device).eval()

    @torch.no_grad()
    def predict(self, group: GroupData) -> Prediction:
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        arr, tf = preprocess_images(group.images)
        images = torch.from_numpy(arr).to(self.device)
        cuda = self.device.startswith("cuda")

        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device_type="cuda" if cuda else "cpu", dtype=self.dtype, enabled=self.dtype != torch.float32):
            out = self.model(images)
        if cuda:
            torch.cuda.synchronize()
        runtime = time.perf_counter() - t0

        extrinsic, intrinsic = pose_encoding_to_extri_intri(out["pose_enc"], images.shape[-2:])

        def np32(x: torch.Tensor) -> np.ndarray:
            return x[0].float().cpu().numpy()

        return Prediction(
            w2c=to_homogeneous(np32(extrinsic).astype(np.float64)),
            K=np32(intrinsic).astype(np.float64),
            depth=np32(out["depth"])[..., 0],
            depth_conf=np32(out["depth_conf"]),
            points=np32(out["world_points"]),
            points_conf=np32(out["world_points_conf"]),
            transform=tf,
            model=self.name,
            extras={
                "runtime_s": runtime,
                "checkpoint": self.checkpoint,
                "dtype": str(self.dtype).removeprefix("torch."),
                "device": torch.cuda.get_device_name() if cuda else "cpu",
            },
        )
