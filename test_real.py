"""Evaluate RAW and sRGB denoising on preprocessed real SPAD pairs."""

import argparse
from pathlib import Path

from dataset.real_dataset import RealSPADDataset
from evaluation import add_test_arguments, evaluate, setup_evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_test_arguments(parser)
    parser.add_argument("--data-root", required=True, type=Path,
                        help="RealSPAD root with numeric case folders containing info.txt, noisy.TIFF and gt.TIFF")
    parser.add_argument("--case-ids", type=int, nargs="+", help="Evaluate only these case IDs")
    args = parser.parse_args()
    dataset = RealSPADDataset(args.data_root, args.resources_dir, args.case_ids)
    model, device, lpips_model = setup_evaluation(args)
    evaluate(dataset, args, model, device, lpips_model, synthetic=False, save_dir=args.save_dir)


if __name__ == "__main__":
    main()
