import re
from pathlib import Path

import numpy as np
import tifffile
from torch.utils.data import Dataset

from dataset.spad import NUM_FRAMES, RESOURCE_DIR, WHITE_LEVEL, SpadCalibration, pack_raw


def parse_info(path):
    text = path.read_text()
    exposure = re.search(r"t\s*:\s*(\S+)", text)
    bit_depth = re.search(r"b\s*:\s*(\d+)", text)
    if not exposure or not bit_depth:
        raise ValueError(f"Expected exposure time in seconds (t) and bit depth (b) in {path}")
    seconds, bit = float(exposure[1]), int(bit_depth[1])
    if not np.isfinite(seconds) or seconds <= 0 or bit not in NUM_FRAMES:
        raise ValueError(f"Invalid exposure or unsupported bit depth in {path}")
    return seconds, bit


class RealSPADDataset(Dataset):
    """Read preprocessed case folders with info.txt, noisy.TIFF and gt.TIFF."""

    def __init__(self, root_dir, resources_dir=RESOURCE_DIR, case_ids=None):
        self.calibration = SpadCalibration(resources_dir)
        root = Path(root_dir)
        available = {
            int(path.name): path for path in sorted(root.iterdir())
            if path.is_dir() and path.name.isdecimal() and (path / "info.txt").is_file()
        }
        selected = sorted(available) if case_ids is None else case_ids
        self.samples = []
        for case_id in selected:
            if case_id not in available:
                raise FileNotFoundError(f"Case {case_id} with info.txt not found in {root}")
            folder = available[case_id]
            noisy, gt = folder / "noisy.TIFF", folder / "gt.TIFF"
            for path in (noisy, gt):
                if not path.is_file():
                    raise FileNotFoundError(f"Preprocessed TIFF not found: {path}")
            seconds, bit = parse_info(folder / "info.txt")
            self.samples.append((noisy, gt, seconds, bit))
        if not self.samples:
            raise FileNotFoundError(f"No preprocessed real SPAD pairs found in {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        noisy_path, gt_path, seconds, bit = self.samples[index]
        noisy = tifffile.imread(noisy_path).astype(np.float32)
        gt = tifffile.imread(gt_path).astype(np.float32)
        if gt.shape != noisy.shape:
            raise ValueError(f"Mosaic shape mismatch for {noisy_path} and {gt_path}")
        corrected = self.calibration.correct(noisy, bit, seconds)
        return {
            "input": np.clip(corrected / WHITE_LEVEL[bit], 0, 1),
            "gt": np.clip(pack_raw(gt) / WHITE_LEVEL[bit], 0, 1),
            "original": pack_raw(noisy),
            "num_frames": NUM_FRAMES[bit],
            "fn": noisy_path.parent.name,
        }
