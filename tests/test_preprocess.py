import cv2
import numpy as np
import pytest

from dr_grade.preprocess import (
    augment,
    ben_graham,
    crop_black_borders,
    load_image,
    pad_to_square,
    preprocess,
    resize,
)


def fake_fundus(h: int, w: int, radius: int, noise: int = 0, seed: int = 0) -> np.ndarray:
    """Black canvas with a bright reddish disc in the centre, like a fundus photo."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    cv2.circle(img, (w // 2, h // 2), radius, (180, 90, 40), thickness=-1)
    if noise:
        img = np.clip(img + rng.integers(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img


def test_crop_removes_black_border():
    img = fake_fundus(300, 400, radius=100)
    out = crop_black_borders(img)
    assert out.shape == (201, 201, 3)
    # No all-black row or column left on the edges.
    for edge in (out[0], out[-1], out[:, 0], out[:, -1]):
        assert edge.max() > 10


def test_crop_ignores_dark_sensor_noise():
    img = fake_fundus(300, 400, radius=100, noise=8)
    assert crop_black_borders(img, threshold=10).shape == (201, 201, 3)


def test_crop_all_black_returns_input():
    img = np.zeros((50, 60, 3), np.uint8)
    assert crop_black_borders(img) is img


def test_pad_to_square_centres_content():
    img = np.full((100, 60, 3), 200, np.uint8)
    out = pad_to_square(img)
    assert out.shape == (100, 100, 3)
    assert out[:, :20].max() == 0 and out[:, 80:].max() == 0
    assert (out[:, 20:80] == 200).all()


@pytest.mark.parametrize("shape", [(1000, 1500), (300, 200), (64, 64)])
def test_resize_shape(shape):
    img = fake_fundus(*shape, radius=min(shape) // 3)
    assert resize(img, 128).shape == (128, 128, 3)


@pytest.mark.parametrize("use_bg", [False, True])
def test_preprocess_output(use_bg):
    img = fake_fundus(600, 900, radius=250)
    out = preprocess(img, size=512, use_ben_graham=use_bg)
    assert out.shape == (512, 512, 3)
    assert out.dtype == np.uint8


def test_preprocess_disc_fills_frame():
    # After cropping, the disc should touch all four edges of the output.
    out = preprocess(fake_fundus(600, 900, radius=250), size=128)
    gray = out.mean(axis=2)
    assert gray[64, :3].max() > 50 and gray[64, -3:].max() > 50
    assert gray[:3, 64].max() > 50 and gray[-3:, 64].max() > 50


def test_ben_graham_flat_region_maps_to_grey():
    img = np.full((256, 256, 3), 150, np.uint8)
    out = ben_graham(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    # Uniform input: centre becomes ~128, outside the 90% circle is exactly 128.
    assert np.abs(out[128, 128].astype(int) - 128).max() <= 2
    assert (out[0, 0] == 128).all()


def test_ben_graham_no_bands_at_rim_or_cut_edges():
    # A flat disc whose top and bottom are cut off (common in APTOS), padded to square.
    disc = fake_fundus(400, 400, radius=200)[60:340]
    img = pad_to_square(disc)
    out = ben_graham(img)
    # Flat colour has no detail, so every pixel, including those next to the
    # background, should map to ~128.
    assert np.abs(out.astype(int) - 128).max() <= 3


def test_augment_is_seeded_and_keeps_shape():
    img = fake_fundus(128, 128, radius=50, noise=30)
    a = augment(img, np.random.default_rng(7))
    b = augment(img, np.random.default_rng(7))
    c = augment(img, np.random.default_rng(8))
    assert a.shape == img.shape and a.dtype == np.uint8
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_augment_jitter_clips_instead_of_wrapping():
    img = np.zeros((32, 32, 3), np.uint8)
    out = augment(img, np.random.default_rng(0), max_brightness=50, max_contrast=0)
    # Black stays black or brightens uniformly; it never wraps to bright values.
    assert len(np.unique(out)) == 1


def test_load_image_roundtrip_rgb(tmp_path):
    img = fake_fundus(40, 50, radius=15)
    path = tmp_path / "x.png"
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    assert np.array_equal(load_image(path), img)


def test_load_image_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.png")
