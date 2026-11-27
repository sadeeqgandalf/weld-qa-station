# Back-Pressure Tests for Module 1: Physics-Informed Weld Augmentations
from pathlib import Path
import random
import numpy as np

from src.weld_augment import (
    BBox,
    add_motion_blur_and_noise,
    add_specular_glare,
    apply_lab_clahe,
    flip_with_boxes,
    poisson_copy_paste_defect,
    save_augmentation_audit_grid,
)


def _dummy_steel_img(h: int = 240, w: int = 320) -> np.ndarray:
    rng = np.random.default_rng(7)
    base = np.full((h, w, 3), (95, 100, 110), dtype=np.uint8)
    noise = rng.integers(-12, 13, size=(h, w, 3), dtype=np.int16)
    return np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def test_clahe_glare_and_motion_preserve_shape_and_dtype() -> None:
    img = _dummy_steel_img()
    rng = random.Random(42)

    clahe = apply_lab_clahe(img)
    glare = add_specular_glare(img, rng)
    blur = add_motion_blur_and_noise(img, rng)

    for out in (clahe, glare, blur):
        assert out.shape == img.shape
        assert out.dtype == np.uint8
    assert int(glare.max()) > int(img.max())


def test_poisson_copy_paste_adds_valid_inbounds_box() -> None:
    base = _dummy_steel_img()
    donor = _dummy_steel_img()
    donor[50:110, 60:140] = (30, 40, 160)  # Synthetic dark crack/rust patch
    donor_box = BBox(cls_id=3, x1=60.0, y1=50.0, x2=140.0, y2=110.0)

    blended, boxes = poisson_copy_paste_defect(base, [], donor, donor_box, random.Random(1))
    assert blended.shape == base.shape
    assert len(boxes) == 1
    b = boxes[0]
    assert b.cls_id == 3
    assert 0 <= b.x1 < b.x2 <= base.shape[1]
    assert 0 <= b.y1 < b.y2 <= base.shape[0]


def test_double_flip_is_exact_identity() -> None:
    img = _dummy_steel_img()
    boxes = [BBox(cls_id=1, x1=40.0, y1=30.0, x2=120.0, y2=95.0)]

    for horiz in (True, False):
        f1, b1 = flip_with_boxes(img, boxes, horizontal=horiz)
        f2, b2 = flip_with_boxes(f1, b1, horizontal=horiz)
        assert np.array_equal(f2, img)
        assert b2 == boxes


def test_audit_grid_saves_png(tmp_path: Path) -> None:
    img = _dummy_steel_img()
    out = save_augmentation_audit_grid(img, tmp_path / "audit.png")
    assert out.exists() and out.stat().st_size > 10_000
