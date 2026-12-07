from pathlib import Path

import cv2
import numpy as np


RESOURCE_DIR = Path(__file__).resolve().parents[1] / "resources"
NUM_FRAMES = {4: 15, 8: 255, 12: 4080}
WHITE_LEVEL = {4: 59, 8: 1701, 12: 38529}
BLACK_LEVEL = {bit: round(512 * WHITE_LEVEL[bit] / 16383) for bit in (8, 12)}


def pack_raw(raw):
    return np.stack((raw[0::2, 0::2], raw[0::2, 1::2],
                     raw[1::2, 0::2], raw[1::2, 1::2]))


def unpack_raw(raw):
    _, height, width = raw.shape
    mosaic = np.empty((height * 2, width * 2), dtype=raw.dtype)
    mosaic[0::2, 0::2] = raw[0]
    mosaic[0::2, 1::2] = raw[1]
    mosaic[1::2, 0::2] = raw[2]
    mosaic[1::2, 1::2] = raw[3]
    return mosaic


def repair_bad_pixels(image, mask):
    corrected = image.copy()
    remaining = mask.copy()
    for size in (3, 5, 7, 9):
        if not remaining.any():
            break
        kernel = np.ones((size, size), dtype=np.float32)
        kernel[size // 2, size // 2] = 0
        valid_image = corrected.copy()
        valid_image[remaining] = 0
        neighbor_sum = cv2.filter2D(valid_image, -1, kernel)
        neighbor_count = cv2.filter2D((~remaining).astype(np.float32), -1, kernel)
        can_fill = remaining & (neighbor_count > 0)
        corrected[can_fill] = neighbor_sum[can_fill] / neighbor_count[can_fill]
        remaining[can_fill] = False

    if remaining.any():
        valid = image[~mask]
        peak = max(float(np.percentile(valid, 99)) if valid.size else 1.0, 1.0)
        encoded = np.clip(corrected / peak * 255, 0, 255).astype(np.uint8)
        fixed = cv2.inpaint(encoded, remaining.astype(np.uint8), 7, cv2.INPAINT_TELEA)
        corrected[remaining] = (fixed.astype(np.float32) / 255 * peak)[remaining]
    return corrected


class SpadCalibration:
    def __init__(self, resources_dir=RESOURCE_DIR):
        resources_dir = Path(resources_dir)
        self.dcr_k = np.load(resources_dir / "dcr_k.npy").astype(np.float32)
        self.dcr_b = np.load(resources_dir / "dcr_b.npy").astype(np.float32)
        self.gain = np.load(resources_dir / "gain_map_cfa.npy").astype(np.float32)
        self.bad_pixels = np.load(resources_dir / "bad_pixel_map_cfa.npy").astype(bool)
        if (
            self.gain.ndim != 3
            or self.gain.shape[0] != 4
            or self.bad_pixels.shape != self.gain.shape
            or self.dcr_k.shape != self.dcr_b.shape
            or self.dcr_k.shape != tuple(2 * size for size in self.gain.shape[1:])
        ):
            raise ValueError(f"Mismatched SPAD calibration shapes in {resources_dir}")
        self.bad_pixels_mosaic = unpack_raw(self.bad_pixels)

    def correct(self, counts, bit_depth, exposure_seconds):
        """Apply pile-up inversion, dark-shading correction, gain and repair."""
        if counts.shape != self.dcr_k.shape:
            raise ValueError(f"Expected mosaic shape {self.dcr_k.shape}, got {counts.shape}")
        frames = NUM_FRAMES[bit_depth]
        white = WHITE_LEVEL[bit_depth]
        probability = counts.astype(np.float32, copy=False) / frames
        measured = -np.log(np.clip(1 - probability, 1e-12, 1)) * frames
        measured = np.minimum(measured, white)
        bias = self.dcr_k * exposure_seconds + frames * self.dcr_b
        bias[self.bad_pixels_mosaic] = 0
        corrected = pack_raw(np.clip(measured - bias, 0, white)) * self.gain
        corrected = np.nan_to_num(corrected, nan=0.0, posinf=0.0, neginf=0.0)
        for channel in range(4):
            corrected[channel] = repair_bad_pixels(corrected[channel], self.bad_pixels[channel])
        return np.clip(corrected, 0, white)
