"""Resize/crop bookkeeping between original images and model resolution.

A model sees images that were resized (and maybe cropped). To compare its output
with ground truth, the ground-truth depth and intrinsics are brought to the same
resolution with the same :class:`ImageTransform`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ImageTransform:
    """Resize ``(src_width, src_height) -> (resized_width, resized_height)``, then crop.

    The crop keeps ``[crop_y, crop_y + out_height) x [crop_x, crop_x + out_width)`` of the
    resized image.
    """

    src_width: int
    src_height: int
    resized_width: int
    resized_height: int
    crop_x: int = 0
    crop_y: int = 0
    out_width: int | None = None
    out_height: int | None = None

    @property
    def width(self) -> int:
        return self.out_width if self.out_width is not None else self.resized_width

    @property
    def height(self) -> int:
        return self.out_height if self.out_height is not None else self.resized_height

    @property
    def scale_x(self) -> float:
        return self.resized_width / self.src_width

    @property
    def scale_y(self) -> float:
        return self.resized_height / self.src_height

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ImageTransform":
        return cls(**d)

    # -- application -------------------------------------------------------------

    def _crop(self, a: np.ndarray) -> np.ndarray:
        return a[self.crop_y : self.crop_y + self.height, self.crop_x : self.crop_x + self.width]

    def apply_image(self, img: np.ndarray) -> np.ndarray:
        """uint8 RGB (H, W, 3) -> transformed uint8 image (bicubic, like VGGT/PIL)."""
        self._check_shape(img)
        pil = Image.fromarray(img).resize((self.resized_width, self.resized_height), Image.Resampling.BICUBIC)
        return self._crop(np.asarray(pil))

    def apply_depth(self, depth: np.ndarray) -> np.ndarray:
        """Depth (H, W) -> transformed depth (nearest neighbour, keeps invalid = 0)."""
        self._check_shape(depth)
        out = cv2.resize(
            depth.astype(np.float32), (self.resized_width, self.resized_height), interpolation=cv2.INTER_NEAREST
        )
        return self._crop(out)

    def apply_intrinsics(self, K: np.ndarray) -> np.ndarray:
        """Intrinsics (..., 3, 3) of the source image -> intrinsics of the output image."""
        K = np.array(K, dtype=np.float64, copy=True)
        sx, sy = self.scale_x, self.scale_y
        K[..., 0, 0] *= sx
        K[..., 1, 1] *= sy
        K[..., 0, 1] *= sx
        # pixel centres at integer coordinates: u' = (u + 0.5) * s - 0.5
        K[..., 0, 2] = (K[..., 0, 2] + 0.5) * sx - 0.5 - self.crop_x
        K[..., 1, 2] = (K[..., 1, 2] + 0.5) * sy - 0.5 - self.crop_y
        return K

    def _check_shape(self, a: np.ndarray) -> None:
        if a.shape[0] != self.src_height or a.shape[1] != self.src_width:
            raise ValueError(f"expected {self.src_height}x{self.src_width} input, got {a.shape[:2]}")


def identity_transform(width: int, height: int) -> ImageTransform:
    return ImageTransform(width, height, width, height)


def vggt_crop_transform(width: int, height: int, target: int = 518, patch: int = 14) -> ImageTransform:
    """Replicates ``vggt.utils.load_fn.load_and_preprocess_images(mode="crop")``.

    Width is resized to ``target``; height keeps the aspect ratio, rounded to a multiple
    of ``patch``, and is centre-cropped to ``target`` if larger. For TUM (640x480)
    this gives 518x392 without cropping.
    """
    new_w = target
    new_h = round(height * (new_w / width) / patch) * patch
    crop_y = (new_h - target) // 2 if new_h > target else 0
    out_h = target if new_h > target else new_h
    return ImageTransform(width, height, new_w, new_h, crop_x=0, crop_y=crop_y, out_width=new_w, out_height=out_h)
