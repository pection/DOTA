"""Train DOTA.

Example (the paper's setting: MJSynth + SynthText, ResNet-50 backbone, CRF):

    python train.py \\
        --train-data data/data_lmdb_release/training \\
        --val-data data/data_lmdb_release/validation \\
        --preset base --pretrained-backbone --augment \\
        --output runs/dota_crf

See README.md for every option.
"""

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from dota import DOTA, DOTAConfig, save_checkpoint
from dota.adaptive_dropout import AdaptiveDropoutController
from dota.data import Collate, ImageTransform, build_dataset
from dota.engine import pick_device, run_evaluation


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train DOTA for scene text recognition.")
    g = p.add_argument_group("data")
    g.add_argument(
        "--train-data",
        nargs="+",
        required=True,
        help="LMDB folders, labels.txt folders, or parents of them",
    )
    g.add_argument("--val-data", nargs="+", required=True)
    g.add_argument("--output", required=True, help="folder for checkpoints and logs")
    g.add_argument("--augment", action="store_true", help="light photometric/rotation jitter")
    g.add_argument("--workers", type=int, default=4)

    g = p.add_argument_group("model")
    g.add_argument("--preset", default="base", choices=sorted(DOTAConfig.PRESETS))
    g.add_argument(
        "--charset",
        default="36",
        help='"36" (0-9a-z, case-insensitive), "94", or the characters themselves',
    )
    g.add_argument("--max-length", type=int, default=25)
    g.add_argument("--img-size", type=int, nargs=2, default=[32, 128], metavar=("H", "W"))
    g.add_argument(
        "--no-crf", action="store_true", help='train "DOTA + Adaptive Dropout" without CRF'
    )
    g.add_argument(
        "--pretrained-backbone",
        action="store_true",
        help="start ResNet-50 from torchvision ImageNet weights (downloads 98 MB)",
    )

    g = p.add_argument_group("optimization")
    g.add_argument("--batch-size", type=int, default=96)
    g.add_argument("--num-iters", type=int, default=300000)
    g.add_argument("--val-every", type=int, default=2000)
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--weight-decay", type=float, default=0.05)
    g.add_argument("--warmup-iters", type=int, default=1000)
    g.add_argument(
        "--lr-patience",
        type=int,
        default=3,
        help="validations without improvement before the LR is reduced",
    )
    g.add_argument("--lr-factor", type=float, default=0.5)
    g.add_argument("--grad-clip", type=float, default=5.0)
    g.add_argument("--amp", action="store_true", help="mixed precision (CUDA only)")

    g = p.add_argument_group("adaptive dropout")
    g.add_argument("--dropout", type=float, default=0.1, help="starting rate")
    g.add_argument("--dropout-min", type=float, default=0.0)
    g.add_argument("--dropout-max", type=float, default=0.3)
    g.add_argument("--dropout-step", type=float, default=0.02)
    g.add_argument("--dropout-tolerance", type=float, default=0.05)
    g.add_argument("--fixed-dropout", action="store_true", help="keep the starting rate")

    g = p.add_argument_group("misc")
    g.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--log-every", type=int, default=100)
    g.add_argument("--resume", default=None, help="checkpoint (last.pt) to continue from")
    return p.parse_args(argv)


def param_groups(model, weight_decay):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(("pos_embed", "cls_token")) or name.startswith("crf."):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.output, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)

    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        config = DOTAConfig.from_dict(ckpt["config"])
    else:
        config = DOTAConfig.from_preset(
            args.preset,
            charset=args.charset,
            max_length=args.max_length,
            img_height=args.img_size[0],
            img_width=args.img_size[1],
            use_crf=not args.no_crf,
            dropout=args.dropout,
        )
    model = DOTA(config)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
    elif args.pretrained_backbone:
        model.load_imagenet_backbone()
    model.to(device)
    tokenizer = model.tokenizer

    train_tf = ImageTransform(config.img_height, config.img_width, config.in_channels, args.augment)
    val_tf = ImageTransform(config.img_height, config.img_width, config.in_channels)
    train_set = build_dataset(args.train_data, tokenizer, train_tf)
    val_set = build_dataset(args.val_data, tokenizer, val_tf)
    collate = Collate(tokenizer)
    loader_kw = dict(
        num_workers=args.workers,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kw
    )
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, **loader_kw)

    optimizer = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=args.lr)
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=args.lr_factor, patience=args.lr_patience
    )
    controller = AdaptiveDropoutController(
        model, args.dropout_min, args.dropout_max, args.dropout_step, args.dropout_tolerance
    )
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    iteration, best_acc = 0, -1.0
    if ckpt is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
        plateau.load_state_dict(ckpt["scheduler"])
        iteration, best_acc = ckpt["iteration"], ckpt["best_accuracy"]

    n_params = sum(p.numel() for p in model.parameters())
    print(
        "DOTA %.1fM parameters on %s | train %d images | val %d images | CRF %s"
        % (n_params / 1e6, device, len(train_set), len(val_set), config.use_crf)
    )
    with open(os.path.join(args.output, "config.json"), "w") as f:
        json.dump({"model": config.to_dict(), "args": vars(args)}, f, indent=2)
    log_path = os.path.join(args.output, "log.jsonl")

    running, seen, start = 0.0, 0, time.time()
    while iteration < args.num_iters:
        for images, _, targets in train_loader:
            model.train()
            iteration += 1
            if iteration <= args.warmup_iters:
                for group in optimizer.param_groups:
                    group["lr"] = args.lr * iteration / args.warmup_iters
            images, targets = images.to(device, non_blocking=True), targets.to(device)
            with torch.autocast(device.type, enabled=use_amp):
                emissions = model(images)
            loss = model.loss(emissions.float(), targets)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError("loss is %s at iteration %d" % (loss_value, iteration))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            running += loss_value
            seen += 1

            if iteration % args.log_every == 0:
                print(
                    "iter %d | loss %.4f | lr %.2e | dropout %.3f | %.1f it/s"
                    % (
                        iteration,
                        running / seen,
                        optimizer.param_groups[0]["lr"],
                        controller.rate,
                        args.log_every / (time.time() - start),
                    )
                )
                start = time.time()

            if iteration % args.val_every == 0 or iteration == args.num_iters:
                train_loss = running / max(seen, 1)
                val = run_evaluation(model, val_loader, device)
                if not args.fixed_dropout and val["loss"] is not None:
                    controller.update(train_loss, val["loss"])
                if iteration > args.warmup_iters:
                    plateau.step(val["accuracy"])
                is_best = val["accuracy"] > best_acc
                best_acc = max(best_acc, val["accuracy"])
                record = {
                    "iteration": iteration,
                    "train_loss": train_loss,
                    "val_loss": val["loss"],
                    "val_accuracy": val["accuracy"],
                    "val_ned": val["ned"],
                    "lr": optimizer.param_groups[0]["lr"],
                    "dropout": controller.rate,
                }
                print(
                    "validation | "
                    + " | ".join(
                        "%s %s" % (k, ("%.4f" % v) if isinstance(v, float) else v)
                        for k, v in record.items()
                    )
                )
                with open(log_path, "a") as f:
                    f.write(json.dumps(record) + "\n")
                state = dict(
                    optimizer=optimizer.state_dict(),
                    scheduler=plateau.state_dict(),
                    iteration=iteration,
                    best_accuracy=best_acc,
                )
                save_checkpoint(os.path.join(args.output, "last.pt"), model, **state)
                if is_best:
                    save_checkpoint(os.path.join(args.output, "best.pt"), model, **state)
                running, seen = 0.0, 0
                start = time.time()

            if iteration >= args.num_iters:
                break
    print("done | best validation accuracy %.2f%% | checkpoints in %s" % (best_acc, args.output))


if __name__ == "__main__":
    main()
