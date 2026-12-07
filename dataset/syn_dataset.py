from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from dataset.spad import BLACK_LEVEL, NUM_FRAMES, RESOURCE_DIR, WHITE_LEVEL, SpadCalibration, unpack_raw


class SynSPADDataset(Dataset):
    """Read matching packed RAW NPY files in split/gt/{bit}bit and split/{ms}ms/{bit}bit."""

    def __init__(self, root_dir, mode="train", resources_dir=RESOURCE_DIR,
                 bit_depths=(8, 12), exposure_times=(30, 60)):
        if mode not in ("train", "eval", "test", "evaltest"):
            raise ValueError(f"Unknown synthetic split {mode!r}")
        self.calibration = SpadCalibration(resources_dir)
        self.samples = []
        root = Path(root_dir)
        for split in ("eval", "test") if mode == "evaltest" else (mode,):
            for bit in bit_depths:
                gt_dir = root / split / "gt" / f"{bit}bit"
                if not gt_dir.is_dir():
                    raise FileNotFoundError(f"Synthetic ground-truth folder not found: {gt_dir}")
                for gt_path in sorted(gt_dir.glob("*.npy")):
                    if gt_path.name.startswith("."):
                        continue
                    paths = [
                        root / split / f"{exposure}ms" / f"{bit}bit" / gt_path.name
                        for exposure in exposure_times
                    ]
                    if all(path.is_file() for path in paths):
                        self.samples.extend(
                            (gt_path, noisy_path, bit, exposure)
                            for noisy_path, exposure in zip(paths, exposure_times)
                        )
        if not self.samples:
            raise FileNotFoundError(f"No matching synthetic pairs for {mode!r} in {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        gt_path, noisy_path, bit, exposure = self.samples[index]
        gt = np.load(gt_path).astype(np.float32)
        original = np.load(noisy_path).astype(np.float32)
        expected = self.calibration.gain.shape
        if gt.shape != expected or original.shape != expected:
            raise ValueError(f"Expected packed RAW shape {expected} for {gt_path} and {noisy_path}")

        corrected = self.calibration.correct(unpack_raw(original), bit, exposure / 1000.0)
        black = BLACK_LEVEL[bit]
        raw_range = WHITE_LEVEL[bit] - black
        return {
            "input": np.clip(corrected / raw_range, 0, 1),
            "gt": np.clip((gt - black) / raw_range, 0, 1),
            "original": original,
            "num_frames": NUM_FRAMES[bit],
            "fn": gt_path.name,
        }
