"""π³ (Pi3) adapter (needs the ``[model]`` extra; a CUDA GPU in practice).

Reference: https://github.com/yyfz/Pi3. Code: BSD 3-Clause. Weights ``yyfz233/Pi3`` on the
Hugging Face hub: research and academic use only (CC BY-NC 4.0 per the GitHub README;
BSD-2-Clause for academic use per the model card, commercial use on request).

π³ is permutation-equivariant: unlike VGGT it has no reference view, so the order of
the input images (e.g. a distractor in first position) should not matter.

Notes:
- Preprocessing replicates ``pi3.utils.basic.load_images_as_tensor`` in memory
  (:func:`va4mr.image_ops.pi3_resize_transform`: about 255,000 pixels, sides multiples
  of 14, LANCZOS, no crop; values in [0, 1]). The model normalises with the ImageNet
  mean and standard deviation itself.
- Outputs: ``camera_poses`` are camera-to-world (OpenCV) in an arbitrary world frame;
  ``local_points`` are camera-frame points (z = exp(.) > 0); ``points`` are the poses
  applied to the local points; ``conf`` are logits (sigmoid gives (0, 1)).
- π³ predicts no intrinsics. :func:`va4mr.geometry.fit_intrinsics` fits fx and fy per view from the
  local points with the principal point at the image centre (like
  ``pi3.utils.geometry.recover_intrinsic_from_rays_d(force_center_principal_point=True)``),
  weighted by confidence.
- Depth is the local z. There is one confidence head, used for both depth and points.
- Because the world points are built from the local points and the poses, the
  depth-vs-point-map score measures only how well the local points follow the fitted
  pinhole camera. For VGGT it compares two separate heads.
- The world frame is kept as predicted; all metrics and scores are invariant to it.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from ..data.groups import GroupData
from ..geometry import fit_intrinsics, invert_se3
from ..image_ops import ImageTransform, pi3_resize_transform
from .base import GeometryModel, Prediction
from .vggt_model import default_dtype


def preprocess_images(images: list[np.ndarray]) -> tuple[np.ndarray, ImageTransform]:
    """uint8 RGB images (all the same size) -> float32 array (S, 3, H, W) in [0, 1]."""
    shapes = {img.shape for img in images}
    if len(shapes) != 1:
        raise ValueError(f"all images in a group must have the same size, got {shapes}")
    H0, W0 = images[0].shape[:2]
    tf = pi3_resize_transform(W0, H0)
    arr = np.stack([tf.apply_image(img) for img in images]).astype(np.float32) / 255.0
    return arr.transpose(0, 3, 1, 2), tf


class Pi3Model(GeometryModel):
    name = "pi3"

    def __init__(self, checkpoint: str = "yyfz233/Pi3", device: str | None = None, dtype: torch.dtype | None = None):
        from pi3.models.pi3 import Pi3

        self.checkpoint = checkpoint
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or default_dtype(self.device)
        self.model = Pi3.from_pretrained(checkpoint).to(self.device).eval()

    @torch.no_grad()
    def predict(self, group: GroupData) -> Prediction:
        arr, tf = preprocess_images(group.images)
        images = torch.from_numpy(arr)[None].to(self.device)  # (1, S, 3, H, W)
        cuda = self.device.startswith("cuda")

        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device_type="cuda" if cuda else "cpu", dtype=self.dtype, enabled=self.dtype != torch.float32):
            out = self.model(images)
        if cuda:
            torch.cuda.synchronize()
        runtime = time.perf_counter() - t0

        def np64(x: torch.Tensor) -> np.ndarray:
            return x[0].double().cpu().numpy()

        c2w = np64(out["camera_poses"])
        local = np64(out["local_points"])
        conf = 0.5 * (1.0 + np.tanh(0.5 * np64(out["conf"])[..., 0]))  # sigmoid of the logits, no overflow
        K = fit_intrinsics(local, conf)
        return Prediction(
            w2c=invert_se3(c2w),
            K=K,
            depth=local[..., 2].astype(np.float32),
            depth_conf=conf.astype(np.float32),
            points=np64(out["points"]).astype(np.float32),
            points_conf=conf.astype(np.float32),
            transform=tf,
            model=self.name,
            extras={
                "runtime_s": runtime,
                "checkpoint": self.checkpoint,
                "dtype": str(self.dtype).removeprefix("torch."),
                "device": torch.cuda.get_device_name() if cuda else "cpu",
                "intrinsics": "fitted to local points, principal point at the centre",
            },
        )
