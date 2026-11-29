import argparse
import json
import platform
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import CLASS_NAMES, LOCDD, seed_worker
from losses import ATMLoss
from models import MODEL_SETTINGS, build_srtrans, loss_config
from utils.runtime import (capture_rng, json_safe, load_checkpoint,
                           new_output_directory, restore_model, restore_rng,
                           save_checkpoint, set_seed, write_json)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="LOCDD root containing train/images and train/labels")
    parser.add_argument("--output-dir", required=True, help="New or empty directory; existing files are protected")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--label-format", choices=("rgb", "index"), default="rgb")
    parser.add_argument("--sort-files", action="store_true", help="Sort filenames instead of historical filesystem order")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle training samples; historical default is off")
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument("--resume", help="Resume a full training state into a NEW output directory")
    initial.add_argument("--init-checkpoint", help="Initialize from a compatible state_dict; restart optimizer")
    parser.add_argument("--save-every", type=int, default=0, help="Also save every N epochs; 0 keeps only last.pt")
    parser.add_argument("--smoke-test", action="store_true", help="Run one training update and save no weights")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or args.save_every < 0:
        parser.error("epochs/batch-size must be positive; workers/save-every must be nonnegative")
    return args


def learning_rate(base_lr, epoch_index, global_step, total_steps):
    return base_lr * (0.1 if epoch_index >= 15 else 1.0) * max(0.0, 1 - global_step / total_steps) ** 0.9


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; install the matching PyTorch build or use --device cpu")
    out = new_output_directory(args.output_dir)
    training = LOCDD(args.data_root, "train", augment=True,
                     label_format=args.label_format, sort_files=args.sort_files)
    loader = DataLoader(training, batch_size=args.batch_size, shuffle=args.shuffle,
                         num_workers=args.workers, pin_memory=device.type == "cuda",
                         worker_init_fn=seed_worker)
    model = build_srtrans().to(device)
    criterion = ATMLoss(num_classes=3, dec_layers=3, config=loss_config()).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=args.weight_decay)
    start_epoch, global_step = 0, 0
    if args.init_checkpoint:
        restore_model(model, load_checkpoint(args.init_checkpoint))
    if args.resume:
        checkpoint = load_checkpoint(args.resume)
        for key in ("model", "optimizer", "epoch", "global_step", "rng", "arguments"):
            if key not in checkpoint:
                raise ValueError("--resume requires a full training checkpoint, missing " + key)
        old = checkpoint["arguments"]
        for key in ("epochs", "batch_size", "lr", "weight_decay", "label_format", "sort_files", "shuffle", "workers"):
            if old[key] != vars(args)[key]:
                raise ValueError("Resume setting differs for {}: {} != {}".format(key, old[key], vars(args)[key]))
        if "model_settings" in checkpoint and checkpoint["model_settings"] != MODEL_SETTINGS:
            raise ValueError("Checkpoint model settings do not match this LOCDD model")
        restore_model(model, checkpoint)
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch, global_step = checkpoint["epoch"], checkpoint["global_step"]
        if checkpoint.get("training_images", len(training)) != len(training):
            raise ValueError("Training dataset size differs from the resumed run")
        restore_rng(checkpoint["rng"])
    if start_epoch >= args.epochs:
        raise ValueError("The resumed checkpoint already reached the requested epoch count")
    metadata = {
        "arguments": vars(args), "model_settings": MODEL_SETTINGS,
        "parameters": sum(p.numel() for p in model.parameters()),
        "training_images": len(training), "class_names": list(CLASS_NAMES),
        "input": "RGB float32 in 0--255; no /255 or ImageNet normalization",
        "python": platform.python_version(), "torch": torch.__version__,
        "training_only": True, "smoke_test": args.smoke_test,
        "start_epoch": start_epoch,
        "checkpoint_policy": "last.pt is the most recent training state; no metric-based selection",
        "training_sample_order": [p.name for p, _ in training.pairs],
    }
    write_json(out / "run.json", metadata)
    total_steps = args.epochs * len(loader)
    history = []
    for epoch_index in range(start_epoch, args.epochs):
        model.train()
        loss_sum, batches = 0.0, 0
        component_sums = {key: 0.0 for key in ("loss_ce", "loss_dice", "loss_mask")}
        started = time.time()
        for batch in tqdm(loader, desc="Train {}/{}".format(epoch_index + 1, args.epochs)):
            image = batch["image"].to(device, non_blocking=True)
            label = batch["label"].to(device, non_blocking=True)
            rate = learning_rate(args.lr, epoch_index, global_step, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = rate
            losses = criterion(model(image), label, ignore_index=4)
            loss = losses["loss_ce"] + losses["loss_dice"] + 2.0 * losses["loss_mask"]
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            global_step += 1
            loss_sum += float(loss.detach())
            for key in component_sums:
                component_sums[key] += float(losses[key].detach())
            batches += 1
            if args.smoke_test:
                break
        epoch = epoch_index + 1
        record = {
            "epoch": epoch, "global_step": global_step, "loss": loss_sum / batches,
            "components": {key: value / batches for key, value in component_sums.items()},
            "lr_last_update": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - started,
        }
        history.append(record)
        write_json(out / "history.json", history)
        print(json.dumps(json_safe(record), allow_nan=False), flush=True)
        if args.smoke_test:
            write_json(out / "smoke_test.json", dict(record, training_updates=1, weights_saved=False))
            return
        state = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "epoch": epoch, "global_step": global_step, "arguments": vars(args),
            "model_settings": MODEL_SETTINGS, "training_images": len(training), "rng": capture_rng(),
        }
        save_checkpoint(out / "last.pt", state)
        if args.save_every and epoch % args.save_every == 0:
            save_checkpoint(out / ("epoch_{:03d}.pt".format(epoch)), state)


if __name__ == "__main__":
    main()
