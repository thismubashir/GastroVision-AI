"""Image preprocessing shared by training and the web application.

Keeping a single implementation guarantees the deployed models see exactly
the same pixels they were trained on.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

from .config import IMAGE_SIZE


def load_rgb(source) -> Image.Image:
    """Open a path or file-like object as an RGB PIL image (EXIF rotation applied)."""
    img = Image.open(source)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def resize_square(img: Image.Image, size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize to size x size with PIL bilinear filtering; returns uint8 HxWx3."""
    return np.asarray(img.resize((size, size), Image.BILINEAR), dtype=np.uint8)


def prepare(source, size: int = IMAGE_SIZE) -> np.ndarray:
    """Path/file-like -> uint8 RGB array of shape (size, size, 3)."""
    return resize_square(load_rgb(source), size)
