"""Evaluate RAW denoising on synthetic SynSPAD pairs."""

import argparse
from pathlib import Path

from dataset.syn_dataset import SynSPADDataset
from evaluation import add_test_arguments, evaluate, setup_evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_test_arguments(parser)
    parser.add_argument("--data-root", required=True, type=Path, help="SynSPAD root with eval/ and/or test/")
    parser.add_argument("--mode", choices=("eval", "test", "evaltest"), default="evaltest")
    parser.add_argument("--bit-depths", type=int, nargs="+", choices=(8, 12), default=(8, 12))
    parser.add_argument("--t-dcrs", type=int, nargs="+", choices=(30, 60), default=(30, 60))
    args = parser.parse_args()
    model, device, lpips_model = setup_evaluation(args)
    for bit in args.bit_depths:
        for exposure in args.t_dcrs:
            dataset = SynSPADDataset(args.data_root, args.mode, args.resources_dir, (bit,), (exposure,))
            save_dir = args.save_dir / args.mode / f"{bit}bit" / f"{exposure}ms" if args.save_dir else None
            print(f"Evaluating {args.mode}, {bit}-bit, T_dcr={exposure} ms", flush=True)
            evaluate(dataset, args, model, device, lpips_model, synthetic=True, save_dir=save_dir)


if __name__ == "__main__":
    main()
