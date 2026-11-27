# Module 1: Physics-Informed Welding & Metal Surface Data Augmentation Engine
from dataclasses import dataclass
from pathlib import Path
import random

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class BBox:
    cls_id: int
    x1: float
    y1: float
    x2: float
    y2: float


def apply_lab_clahe(
    img_bgr: np.ndarray, clip_limit: float = 2.5, grid: tuple[int, int] = (8, 8)
) -> np.ndarray:
    """Enhance hairline cracks & weld-bead texture in L-channel only (preserves rust/HAZ color!)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid)
    merged = cv2.merge((clahe.apply(l_ch), a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def add_specular_glare(
    img_bgr: np.ndarray, rng: random.Random, max_intensity: float = 0.95
) -> np.ndarray:
    """Simulate realistic metallic shop-light glare: crisp elongated specular streaks + blown-out core."""
    h, w = img_bgr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    glare_map = np.zeros((h, w), dtype=np.float32)
    # 2 elongated anisotropic metallic reflections (wide soft halo + tight hot specular core)
    for _ in range(2):
        cx = rng.uniform(0.20 * w, 0.80 * w)
        cy = rng.uniform(0.20 * h, 0.80 * h)
        sx = rng.uniform(0.10 * w, 0.28 * w)
        sy = rng.uniform(0.018 * h, 0.055 * h)  # elongated streak along weld bead
        theta = rng.uniform(0.0, np.pi)

        dx, dy = xx - cx, yy - cy
        xr = dx * np.cos(theta) + dy * np.sin(theta)
        yr = -dx * np.sin(theta) + dy * np.cos(theta)
        halo = np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2))
        core = np.exp(-0.5 * ((xr / (sx * 0.45)) ** 2 + (yr / (sy * 0.45)) ** 2))
        glare_map += 0.45 * halo + 0.75 * core

    intensity = rng.uniform(0.65, max_intensity)
    # Subtle ambient darkening outside glare mimics camera auto-exposure reacting to bright metal
    out = img_bgr.astype(np.float32) * 0.88 + (np.clip(glare_map, 0.0, 1.2)[..., None] * 255.0 * intensity)
    return np.clip(out, 0, 255).astype(np.uint8)


def add_motion_blur_and_noise(
    img_bgr: np.ndarray, rng: random.Random, ksize: int = 7, noise_std: float = 6.0
) -> np.ndarray:
    """Simulate robotic inspection arm vibration + factory camera sensor ISO noise."""
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    angle = rng.uniform(0, 180)
    kernel[ksize // 2, :] = 1.0 / ksize
    rot = cv2.getRotationMatrix2D((ksize / 2 - 0.5, ksize / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (ksize, ksize))
    kernel /= max(float(kernel.sum()), 1e-6)

    blurred = cv2.filter2D(img_bgr, -1, kernel)
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    noise = np_rng.normal(0.0, noise_std, blurred.shape).astype(np.float32)
    return np.clip(blurred.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def poisson_copy_paste_defect(
    base_bgr: np.ndarray,
    base_boxes: list[BBox],
    donor_bgr: np.ndarray,
    donor_box: BBox,
    rng: random.Random,
) -> tuple[np.ndarray, list[BBox]]:
    """Seamlessly blend a rare defect patch onto a target metal/weld image via Poisson cloning."""
    dh, dw = donor_bgr.shape[:2]
    x1, y1 = max(0, int(donor_box.x1)), max(0, int(donor_box.y1))
    x2, y2 = min(dw, int(donor_box.x2)), min(dh, int(donor_box.y2))
    pw, ph = x2 - x1, y2 - y1
    bh, bw = base_bgr.shape[:2]

    if pw < 12 or ph < 12 or pw >= bw - 10 or ph >= bh - 10:
        return base_bgr.copy(), list(base_boxes)

    patch = donor_bgr[y1:y2, x1:x2]
    mask = np.zeros((ph, pw), dtype=np.uint8)
    cv2.ellipse(
        mask, (pw // 2, ph // 2), (max(1, pw // 2 - 2), max(1, ph // 2 - 2)), 0, 0, 360, 255, -1
    )

    cx = rng.randint(pw // 2 + 4, bw - pw // 2 - 4)
    cy = rng.randint(ph // 2 + 4, bh - ph // 2 - 4)

    blended = cv2.seamlessClone(patch, base_bgr.copy(), mask, (cx, cy), cv2.NORMAL_CLONE)
    new_box = BBox(
        cls_id=donor_box.cls_id,
        x1=float(cx - pw // 2),
        y1=float(cy - ph // 2),
        x2=float(cx + pw // 2),
        y2=float(cy + ph // 2),
    )
    return blended, [*base_boxes, new_box]


def flip_with_boxes(
    img_bgr: np.ndarray, boxes: list[BBox], horizontal: bool = True
) -> tuple[np.ndarray, list[BBox]]:
    """Flip image and transform bounding-box coordinates exactly."""
    h, w = img_bgr.shape[:2]
    if horizontal:
        flipped = cv2.flip(img_bgr, 1)
        new_boxes = [BBox(b.cls_id, w - b.x2, b.y1, w - b.x1, b.y2) for b in boxes]
    else:
        flipped = cv2.flip(img_bgr, 0)
        new_boxes = [BBox(b.cls_id, b.x1, h - b.y2, b.x2, h - b.y1) for b in boxes]
    return flipped, new_boxes


def save_augmentation_audit_grid(img_bgr: np.ndarray, out_path: Path, seed: int = 42) -> Path:
    """Render a 2x2 visual audit grid comparing Original vs. Physics-Informed Augmentations."""
    rng = random.Random(seed)
    panels = [
        ("Original Weld / Metal", img_bgr),
        ("LAB-Space CLAHE (Crack Contrast)", apply_lab_clahe(img_bgr)),
        ("Anisotropic Specular Shop Glare", add_specular_glare(img_bgr, rng)),
        ("Cobot Motion Blur + ISO Noise", add_motion_blur_and_noise(img_bgr, rng)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), facecolor="#0f172a")
    for ax, (title, bgr) in zip(axes.ravel(), panels):
        ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(title, color="#f8fafc", fontsize=11, fontweight="bold", pad=8)
        ax.axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, facecolor="#0f172a")
    plt.close(fig)
    return out_path
