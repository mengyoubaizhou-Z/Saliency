import argparse
import csv
import json
from pathlib import Path
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from data import TRAIN_ROOT, PairedDataset, discover, stratified_split
from model import get_device, load_model, log_density, training_scores
from transalnet import ARCHITECTURE, AUTHOR_WEIGHTS, INPUT_SIZE


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(2, device=device)
    count = 0
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.set_grad_enabled(training):
        for images, targets, valid in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = log_density(model, images)
            kl, cc = training_scores(logits, targets, valid)
            loss = (kl + 1 - cc).mean()
            if training:
                loss.backward()
                optimizer.step()
            totals += torch.stack((kl.detach().sum(), cc.detach().sum()))
            count += len(images)
    kl, cc = (totals / count).tolist()
    if not np.isfinite([kl, cc]).all():
        raise FloatingPointError(f"Non-finite metric: KLD={kl}, CC={cc}")
    return {"loss": kl + 1 - cc, "cc": cc, "kld": kl}


def plot_history(rows, path):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), constrained_layout=True)
    for ax, key in zip(axes, ("loss", "cc", "kld")):
        for split in ("fit", "val"):
            ax.plot([r["epoch"] for r in rows], [r[f"{split}_{key}"] for r in rows], ".-", label=split)
        ax.set(xlabel="Epoch", ylabel=key.upper())
        ax.grid(alpha=0.25)
    axes[0].legend()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_best(path, model, epoch, val_cc, split_ids):
    checkpoint = {"architecture": ARCHITECTURE, "model": model.state_dict(), "size": list(INPUT_SIZE),
                  "epoch": epoch, "val_cc": val_cc, "split": split_ids}
    temp = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temp)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune TranSalNet_Dense until validation CC plateaus.")
    parser.add_argument("--weights", type=Path, default=AUTHOR_WEIGHTS,
                        help="Dense SALICON weights or an existing Dense course checkpoint.")
    parser.add_argument("--train-root", type=Path, default=TRAIN_ROOT)
    parser.add_argument("--out", type=Path, default=Path("runs") / time.strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--epochs", type=int, help="Optional maximum number of additional epochs.")
    parser.add_argument("--patience", type=int, default=6,
                        help="Stop after this many consecutive epochs without a higher validation CC.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-6, help="Initial decoder LR. The encoder uses one tenth.")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive.")
    if min(args.batch_size, args.patience, args.lr) <= 0 or args.workers < 0:
        parser.error("Batch size, patience and learning rate must be positive. Workers must be nonnegative.")
    if not args.weights.is_file():
        parser.error(f"Missing Dense checkpoint {args.weights}.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device(args.device)
    fit, val = stratified_split(discover(args.train_root), args.val_fraction, args.seed)
    split_ids = {"fit": sorted(p.key for p in fit), "val": sorted(p.key for p in val)}
    model, state = load_model(args.weights, "cpu")
    if "split" in state and state["split"] != split_ids:
        parser.error("The selected training/validation images must match the starting course checkpoint.")
    start_epoch = state["epoch"] or 0
    torch.manual_seed(args.seed + start_epoch)
    options = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda",
                   persistent_workers=args.workers > 0)
    fit_loader = DataLoader(PairedDataset(fit, augment=True), shuffle=True, **options)
    val_loader = DataLoader(PairedDataset(val), shuffle=False, **options)
    model.to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": args.lr / 10},
        {"params": model.decoder.parameters()},
    ], lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, threshold=0.0, threshold_mode="abs", eps=0.0)
    args.out.mkdir(parents=True, exist_ok=False)
    config = {**vars(args), "architecture": ARCHITECTURE, "size": list(INPUT_SIZE),
              "train_root": str(args.train_root.resolve()), "out": str(args.out.resolve()),
              "weights": str(args.weights.resolve()), "start_epoch": start_epoch,
              "optimizer": "AdamW", "weight_decay": 1e-4, "lr_plateau_patience": 2, "lr_factor": 0.5}
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (args.out / "split.json").write_text(json.dumps(split_ids, indent=2), encoding="utf-8")
    print(f"{device} | fit {len(fit)} | validation {len(val)} | output {args.out}", flush=True)

    initial_cc = run_epoch(model, val_loader, device)["cc"]
    best_cc, best_epoch, stale = initial_cc, start_epoch, 0
    best_path = args.out / "best.pt"
    save_best(best_path, model, best_epoch, best_cc, split_ids)
    schedule.step(initial_cc)
    print(f"Starting checkpoint at epoch {start_epoch} | validation CC {initial_cc:.6f}", flush=True)
    rows = []
    with (args.out / "history.csv").open("w", newline="") as log:
        while stale < args.patience and (args.epochs is None or len(rows) < args.epochs):
            epoch = start_epoch + len(rows) + 1
            start = time.monotonic()
            row = {"epoch": epoch, "encoder_lr": optimizer.param_groups[0]["lr"],
                   "decoder_lr": optimizer.param_groups[1]["lr"]}
            for split, loader, opt in (("fit", fit_loader, optimizer), ("val", val_loader, None)):
                scores = run_epoch(model, loader, device, opt)
                row.update({f"{split}_{k}": v for k, v in scores.items()})
            if not rows:
                writer = csv.DictWriter(log, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            log.flush()
            rows.append(row)
            if row["val_cc"] > best_cc:
                best_cc, best_epoch, stale = row["val_cc"], epoch, 0
                save_best(best_path, model, best_epoch, best_cc, split_ids)
            else:
                stale += 1
            schedule.step(row["val_cc"])
            print(f"Epoch {epoch:02d} | decoder LR {row['decoder_lr']:.2g} | "
                  f"val CC {row['val_cc']:.6f} KLD {row['val_kld']:.5f} | "
                  f"best {best_epoch} | patience {stale}/{args.patience} | "
                  f"{time.monotonic() - start:.1f}s", flush=True)
    plot_history(rows, args.out / "curves.png")
    summary = {"start_epoch": start_epoch, "initial_val_cc": initial_cc, "additional_epochs": len(rows),
               "last_epoch": rows[-1]["epoch"], "best_epoch": best_epoch, "best_val_cc": best_cc,
               "patience": args.patience, "epochs_without_improvement": stale,
               "stop_reason": "early_stopping" if stale == args.patience else "epoch_limit"}
    (args.out / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"{summary['stop_reason']} | best epoch {best_epoch} | validation CC {best_cc:.6f} | {best_path}")


if __name__ == "__main__":
    main()
