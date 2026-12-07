"""Train the four-channel U-Net denoiser on synthetic SPAD-DSC pairs."""

import argparse
import os
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from dataset.spad import RESOURCE_DIR
from dataset.syn_dataset import SynSPADDataset
from models.unet import UNetSeeInDark, load_weights


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path, help="SynSPAD root containing train/ and eval/")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for generated checkpoints")
    parser.add_argument("--resources-dir", type=Path, default=RESOURCE_DIR)
    parser.add_argument("--batch-size", type=int, help="Total batch size across ranks (default: one sample per rank)")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=8, help="Training workers per rank")
    parser.add_argument("--bit-depths", type=int, nargs="+", choices=(8, 12), default=(8, 12))
    parser.add_argument("--t-dcrs", type=int, nargs="+", choices=(30, 60), default=(30, 60))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", help="Default: an available CUDA device, otherwise CPU")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed-precision training")
    parser.add_argument("--resume", type=Path, help="Resume from a trusted full training checkpoint")
    args = parser.parse_args()
    if min(args.epochs, args.eval_every) < 1 or args.num_workers < 0 or (
        args.batch_size is not None and args.batch_size < 1
    ):
        parser.error("epochs, eval-every and batch-size must be positive; num-workers must be non-negative")
    return args


def save_checkpoint(state, path):
    temporary = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            torch.save(state, temporary)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def run_epoch(model, loader, device, use_amp, optimizer=None, scaler=None, show_progress=True):
    training = optimizer is not None
    model.train(training)
    psnr_total = 0.0
    l1_total = 0.0
    with torch.set_grad_enabled(training):
        for sample in tqdm(loader, leave=False, disable=not show_progress):
            inputs = sample["input"].to(device, non_blocking=True)
            target = sample["gt"].to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                predicted = model(inputs)
                loss = torch.sqrt((predicted - target) ** 2 + 1e-12).mean()
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            difference = predicted.detach().float().clamp(0, 1) - target.clamp(0, 1)
            psnr_total += (-10 * torch.log10(difference.square().mean())).item()
            l1_total += difference.abs().mean().item()
    return psnr_total / len(loader), l1_total / len(loader)


def train(args, device, rank, world_size):
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    use_amp = device.type == "cuda" and not args.no_amp
    dataset_options = dict(resources_dir=args.resources_dir, bit_depths=args.bit_depths,
                           exposure_times=args.t_dcrs)
    training = SynSPADDataset(args.data_root, mode="train", **dataset_options)
    sampler = DistributedSampler(training) if world_size > 1 else None
    train_loader = DataLoader(
        training, batch_size=args.batch_size // world_size,
        shuffle=sampler is None, sampler=sampler, num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    if rank == 0:
        validation = SynSPADDataset(args.data_root, mode="eval", **dataset_options)
        val_loader = DataLoader(validation, batch_size=1, pin_memory=device.type == "cuda")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Training samples: {len(training)}; validation samples: {len(validation)}", flush=True)

    base_model = UNetSeeInDark(in_nc=4, out_nc=4, nf=32).to(device)
    optimizer = torch.optim.AdamW(base_model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    start_epoch = 0
    best_psnr = float("-inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        load_weights(base_model, checkpoint)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if use_amp and checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        best_psnr = checkpoint.get("best_psnr", best_psnr)

    model = base_model
    if world_size > 1:
        device_ids = [device.index] if device.type == "cuda" else None
        model = DistributedDataParallel(base_model, device_ids=device_ids)

    for epoch in range(start_epoch, args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        psnr, l1 = run_epoch(model, train_loader, device, use_amp, optimizer, scaler, rank == 0)
        # Match the original schedule, which steps with the zero-based epoch.
        if epoch > 0:
            scheduler.step()
        if rank == 0:
            print(f"Epoch {epoch + 1}: train PSNR={psnr:.3f} dB, L1={l1:.5f}", flush=True)
            improved = False
            if (epoch + 1) % args.eval_every == 0:
                val_psnr, val_l1 = run_epoch(base_model, val_loader, device, use_amp)
                print(f"Epoch {epoch + 1}: eval PSNR={val_psnr:.3f} dB, L1={val_l1:.5f}", flush=True)
                if val_psnr > best_psnr:
                    improved = True
                    best_psnr = val_psnr
            state = {
                "epoch": epoch, "model": base_model.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(), "best_psnr": best_psnr,
            }
            save_checkpoint(state, args.output_dir / "latest_model.pth")
            if improved:
                save_checkpoint(state, args.output_dir / "best_model.pth")
        if world_size > 1:
            dist.barrier()


def main():
    args = parse_args()
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if args.batch_size is None:
        args.batch_size = world_size
    if args.batch_size % world_size:
        raise ValueError("--batch-size must be divisible by the number of ranks")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        if world_size > 1 or device.index is None:
            device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        train(args, device, rank, world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
