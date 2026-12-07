from collections import defaultdict
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataset.spad import RESOURCE_DIR, unpack_raw
from models.unet import UNetSeeInDark, load_weights


CHECKPOINT_DIR = Path(__file__).resolve().parent / "ckpt"
DEFAULT_CHECKPOINT = CHECKPOINT_DIR / "best.pth"


def add_test_arguments(parser):
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CHECKPOINT,
                        help="Trusted U-Net checkpoint or state dict (default: ckpt/best.pth)")
    parser.add_argument("--resources-dir", type=Path, default=RESOURCE_DIR)
    parser.add_argument("--device", help="Default: cuda:0 if available, otherwise CPU")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int, help="Limit per evaluation subset")
    parser.add_argument("--no-lpips", action="store_true", help="Report PSNR and SSIM only")
    parser.add_argument("--save-dir", type=Path, help="Save input, prediction and reference sRGB PNGs here")


def setup_evaluation(args):
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("batch-size must be positive and num-workers must be non-negative")
    if args.max_samples is not None and args.max_samples < 1:
        raise ValueError("max-samples must be positive")
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    model = UNetSeeInDark(in_nc=4, out_nc=4, nf=32).to(device)
    load_weights(model, torch.load(args.ckpt, map_location="cpu", weights_only=False))
    model.eval()
    lpips_model = None
    if not args.no_lpips:
        from lpips import LPIPS

        # The bundled state includes both the AlexNet features and the LPIPS linear layers.
        lpips_model = LPIPS(net="alex", version="0.1", pnet_rand=True, pretrained=False, verbose=False)
        state = torch.load(CHECKPOINT_DIR / "lpips_alex.pth", map_location="cpu", weights_only=True)
        lpips_model.load_state_dict(state)
        lpips_model.to(device).eval()
    return model, device, lpips_model


def to_srgb(packed, white_balance, ccm, synthetic):
    # SID mosaics are RGGB. The SPAD color calibration is BGGR.
    if synthetic:
        packed = packed[[3, 1, 2, 0]]
    balanced = np.clip(packed * white_balance[:, None, None], 0, 1)
    bayer = np.round(unpack_raw(balanced) * 65535.0).astype(np.uint16)
    rgb = cv2.cvtColor(bayer, cv2.COLOR_BayerBGGR2RGB).astype(np.float32) / 65535.0
    linear = np.clip(np.tensordot(rgb, ccm.T, axes=([2], [0])), 0, 1)
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.clip(srgb * 255.0, 0, 255).astype(np.uint8)


def metric_scores(prediction, reference, device, lpips_model):
    rgb = prediction.ndim == 3
    data_range = 255 if rgb else 1.0
    scores = {
        "PSNR": peak_signal_noise_ratio(reference, prediction, data_range=data_range),
        "SSIM": structural_similarity(reference, prediction, data_range=data_range,
                                      channel_axis=-1 if rgb else None),
    }
    if lpips_model is not None:
        pair = []
        for image in (prediction, reference):
            tensor = torch.from_numpy(image.astype(np.float32))
            tensor = tensor.permute(2, 0, 1) / 255 if rgb else tensor.unsqueeze(0).expand(3, -1, -1)
            pair.append(tensor.unsqueeze(0).to(device))
        scores["LPIPS"] = lpips_model(*pair, normalize=True).item()
    return scores


@torch.no_grad()
def evaluate(dataset, args, model, device, lpips_model, *, synthetic, save_dir=None):
    if args.max_samples is not None:
        dataset = Subset(dataset, range(min(args.max_samples, len(dataset))))
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers,
                        pin_memory=device.type == "cuda")
    if not synthetic or save_dir is not None:
        wb = np.load(args.resources_dir / "wb_gain.npy").astype(np.float32)
        ccm = np.load(args.resources_dir / "ccm.npy").astype(np.float32)
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
    metrics = defaultdict(list)
    seen = 0
    for batch in tqdm(loader, desc="Evaluate", leave=False):
        predicted = model(batch["input"].to(device, non_blocking=True)).clamp(0, 1).cpu().numpy()
        for index, prediction in enumerate(predicted):
            seen += 1
            original = np.clip(batch["original"][index].numpy() / int(batch["num_frames"][index]), 0, 1)
            reference = batch["gt"][index].numpy()
            packed = (original, prediction, reference)
            comparisons = {"RAW": tuple(unpack_raw(image) for image in packed)}
            if not synthetic or save_dir is not None:
                srgb = tuple(to_srgb(image, wb, ccm, synthetic) for image in packed)
                if not synthetic:
                    comparisons["sRGB"] = srgb
                if save_dir is not None:
                    prefix = f"{seen:04d}_{Path(batch['fn'][index]).stem}"
                    for label, image in zip(("original", "pred", "gt"), srgb):
                        imageio.imwrite(save_dir / f"{prefix}_{label}.png", image)
            parts = []
            for domain, (input_image, prediction_image, reference_image) in comparisons.items():
                for label, image in (("Input", input_image), ("Denoised", prediction_image)):
                    scores = metric_scores(image, reference_image, device, lpips_model)
                    key = f"{domain} {label}"
                    metrics[key].append(scores)
                    parts.append(f"{key} " + ", ".join(f"{name}={value:.4f}" for name, value in scores.items()))
            tqdm.write(f"{batch['fn'][index]} | " + " | ".join(parts))

    print(f"Evaluated {seen} samples")
    for label, values in metrics.items():
        means = {name: np.mean([entry[name] for entry in values]) for name in values[0]}
        print(f"{label}: " + ", ".join(f"{name}={value:.4f}" for name, value in means.items()))
