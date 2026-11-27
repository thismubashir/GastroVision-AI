"""Shared preprocessing used by training and the web app."""
import io

import numpy as np
import pytest
from PIL import Image

from conftest import needs_dataset
from gastrovision.config import DATASET_DIR, IMAGE_SIZE
from gastrovision.preprocessing import prepare


def _encode(img: Image.Image, fmt: str, **kw) -> io.BytesIO:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    buf.seek(0)
    return buf


@pytest.mark.parametrize("mode,fmt", [("RGB", "JPEG"), ("RGB", "PNG"), ("RGBA", "PNG"), ("L", "PNG"),
                                      ("P", "PNG")])
def test_prepare_outputs_224_rgb_uint8(mode, fmt):
    img = Image.new(mode, (720, 576), color=128 if mode in ("L", "P") else (200, 80, 60, 255)[: len(mode)])
    out = prepare(_encode(img, fmt))
    assert out.shape == (IMAGE_SIZE, IMAGE_SIZE, 3) and out.dtype == np.uint8


def test_prepare_is_deterministic():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8))
    raw = _encode(img, "PNG").getvalue()
    assert np.array_equal(prepare(io.BytesIO(raw)), prepare(io.BytesIO(raw)))


def test_prepare_applies_exif_orientation():
    arr = np.zeros((100, 200, 3), dtype=np.uint8)
    arr[:, :100] = 255  # left half white
    img = Image.fromarray(arr)
    exif = img.getexif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise on display
    rotated = prepare(_encode(img, "JPEG", exif=exif, quality=100))
    expected = prepare(_encode(img.transpose(Image.Transpose.ROTATE_270), "JPEG", quality=100))
    assert np.abs(rotated.astype(int) - expected.astype(int)).mean() < 3


@needs_dataset
def test_training_cache_equals_app_preprocessing(manifest):
    from gastrovision.config import CACHE_DIR

    cache = CACHE_DIR / "images_224.npy"
    if not cache.exists():
        pytest.skip("image cache not built")
    images = np.load(cache, mmap_mode="r")
    for i in manifest.sample(10, random_state=0).index:
        assert np.array_equal(images[i], prepare(DATASET_DIR / manifest.loc[i, "relpath"]))
