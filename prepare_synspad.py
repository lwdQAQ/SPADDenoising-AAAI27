"""Prepare the synthetic training, validation or test pairs from SID Sony RAW files."""

import argparse
from pathlib import Path

import numpy as np
import rawpy

from dataset.spad import BLACK_LEVEL, NUM_FRAMES, RESOURCE_DIR, WHITE_LEVEL, SpadCalibration, pack_raw, unpack_raw


SPLIT_DIR = Path(__file__).resolve().parent / "splits"


def center_crops(packed, crop_height, crop_width):
    _, height, width = packed.shape
    rows, columns = height // crop_height, width // crop_width
    if not rows or not columns:
        raise ValueError(f"Packed RAW shape {packed.shape} is smaller than one calibration crop")
    top = (height - rows * crop_height) // 2
    left = (width - columns * crop_width) // 2
    for row in range(rows):
        for column in range(columns):
            y = top + row * crop_height
            x = left + column * crop_width
            yield packed[:, y:y + crop_height, x:x + crop_width]


def generate(raw_path, output, calibration, bit_depths, exposure_times, rng):
    with rawpy.imread(str(raw_path)) as raw:
        packed = pack_raw(raw.raw_image_visible.astype(np.float32))
    for index, crop in enumerate(center_crops(packed, *calibration.gain.shape[1:])):
        filename = f"{raw_path.stem}_crop{index}.npy"
        for bit in bit_depths:
            frames = NUM_FRAMES[bit]
            gt = np.round(crop * WHITE_LEVEL[bit] / 16383)
            np.save(output / "gt" / f"{bit}bit" / filename, gt)
            signal = np.clip((gt - BLACK_LEVEL[bit]) / calibration.gain, 0, None)
            signal_per_frame = unpack_raw(signal) / frames
            for exposure in exposure_times:
                bias = calibration.dcr_k * (exposure / 1000.0) / frames + calibration.dcr_b
                probability = 1 - np.exp(-signal_per_frame - bias)
                noisy = pack_raw(rng.binomial(frames, probability).astype(np.float32))
                np.save(output / f"{exposure}ms" / f"{bit}bit" / filename, noisy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", required=True, type=Path, help="SID Sony long-exposure RAW directory")
    parser.add_argument("--split-file", type=Path,
                        help="Override the bundled split list with RAW paths relative to --raw-dir")
    parser.add_argument("--split", required=True, choices=("train", "eval", "test"))
    parser.add_argument("--output-root", required=True, type=Path, help="Output SynSPAD root directory")
    parser.add_argument("--resources-dir", type=Path, default=RESOURCE_DIR)
    parser.add_argument("--bit-depths", type=int, nargs="+", choices=(8, 12), default=(8, 12))
    parser.add_argument("--t-dcrs", type=int, nargs="+", choices=(30, 60), default=(30, 60), help="Equivalent DCR exposure in ms")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    split_file = args.split_file if args.split_file is not None else SPLIT_DIR / f"{args.split}.txt"
    paths = [args.raw_dir / line.strip() for line in split_file.read_text().splitlines() if line.strip()]
    if not paths or len({path.stem for path in paths}) != len(paths):
        parser.error("the split list must contain at least one RAW file and unique file stems")
    for path in paths:
        if not path.is_file():
            parser.error(f"RAW file not found: {path}")
    calibration = SpadCalibration(args.resources_dir)
    output = args.output_root / args.split
    for bit in args.bit_depths:
        (output / "gt" / f"{bit}bit").mkdir(parents=True, exist_ok=True)
        for exposure in args.t_dcrs:
            (output / f"{exposure}ms" / f"{bit}bit").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for path in paths:
        generate(path, output, calibration, args.bit_depths, args.t_dcrs, rng)
        print(f"Prepared {path.name}", flush=True)


if __name__ == "__main__":
    main()
