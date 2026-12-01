import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits
import torch
from torch.utils.data import DataLoader, Dataset

from data import TEST_ROOT, TRAIN_ROOT, discover, prepared_input, resized
import metric
from model import display_density, get_device, load_model, log_density, native_map
from predict import predict_one
from spatial_metrics import EMD_LONG_SIDE, emd_score, ssim_score
from transalnet import AUTHOR_WEIGHTS, BEST_CHECKPOINT


class Stimuli(Dataset):
    def __init__(self, pairs, size):
        self.pairs = pairs
        self.size = size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image, (width, height) = prepared_input(self.pairs[index].image, self.size)
        return image, index, width, height


def score_pair(pair, density, size, subset, map_dir):
    pred = native_map(density, size)
    with Image.open(pair.target) as image:
        if image.size != size:
            raise ValueError(f"Image/map size mismatch for {pair.key}: {size}, {image.size}")
        gt = np.asarray(image.convert("L"))
    if not gt.any():
        raise ValueError(f"Empty fixation density for {pair.key}")
    # These two functions are from the course repository. CC is undefined for a constant map.
    cc = None
    if gt.min() != gt.max() and pred.min() != pred.max():
        cc = float(metric.calc_cc_score(gt, pred))
    kld = float(metric.KLD(gt, pred))
    sim = float(np.minimum(gt / float(gt.sum()), pred / float(pred.sum())).sum())
    emd = emd_score(gt, pred)
    ssim = ssim_score(gt, pred)
    if map_dir is not None:
        path = (map_dir / pair.key).with_suffix(".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pred).save(path)
    return dict(image=pair.key, category=pair.category, subset=subset, cc=cc, kld=kld, sim=sim, emd=emd, ssim=ssim)


def aggregate(rows):
    valid = [r["cc"] for r in rows if r["cc"] is not None]
    means = {key: float(np.mean([r[key] for r in rows])) for key in ("kld", "sim", "emd", "ssim")}
    return dict(images=len(rows), valid_cc=len(valid), cc=float(np.mean(valid)) if valid else None, **means)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_examples(rows, pairs, model, size, device, path):
    ranked = sorted((r for r in rows if r["cc"] is not None), key=lambda r: r["cc"])
    if not ranked:
        return
    # Deduplication also lets this plot work on tiny user-supplied datasets.
    picks = dict.fromkeys([*range(min(3, len(ranked))), len(ranked) // 2, len(ranked) - 1])
    by_key = {pair.key: pair for pair in pairs}
    fig, axes = plt.subplots(len(picks), 3, figsize=(9, 1.95 * len(picks)), squeeze=False,
                             constrained_layout=True)
    for axes_row, position in zip(axes, picks):
        row = ranked[position]
        pair = by_key[row["image"]]
        image, _ = resized(pair.image, (162, 288), "RGB")
        target, _ = resized(pair.target, (162, 288), "L")
        pred = predict_one(model, pair.image, size, device)
        preview = Image.fromarray((pred >> 8).astype(np.uint8)).resize((288, 162), Image.Resampling.BILINEAR)
        for ax, photo, title in zip(axes_row, (image, target, preview),
                                    (f"{position + 1}/{len(ranked)}  {pair.key}", "Ground truth",
                                     f"CC {row['cc']:.3f}  KL {row['kld']:.3f}\nEMD {row['emd']:.3f}  SSIM {row['ssim']:.3f}")):
            ax.imshow(photo, cmap="gray", vmin=0, vmax=255)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.savefig(path, dpi=145)
    plt.close(fig)


@torch.inference_mode()
def evaluate(model, pairs, size, device, labels, out, args):
    out.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(Stimuli(pairs, size), batch_size=args.batch_size, num_workers=args.workers,
                        pin_memory=device.type == "cuda")
    map_dir = out / "predictions" if args.save_maps else None
    rows = []
    # Each worker evaluates one native-resolution image. Limit BLAS threads inside each worker.
    with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for images, indices, widths, heights in loader:
            logits = log_density(model, images.to(device, non_blocking=True))
            densities = display_density(logits)[:, 0].cpu().numpy()
            futures = []
            for index, density, width, height in zip(indices.tolist(), densities, widths.tolist(), heights.tolist()):
                pair = pairs[index]
                futures.append(pool.submit(score_pair, pair, density, (width, height), labels[pair.key], map_dir))
            rows.extend(job.result() for job in futures)
            if len(rows) // 200 != (len(rows) - len(futures)) // 200:
                print(f"{out.name}: {len(rows)}/{len(pairs)}", flush=True)

    categories = defaultdict(list)
    subsets = defaultdict(list)
    for row in rows:
        categories[row["category"]].append(row)
        subsets[row["subset"]].append(row)
    summary = {"architecture": model.architecture, "checkpoint": str(args.checkpoint.resolve()),
               "emd_grid_long_side": EMD_LONG_SIDE, "emd_unit": "fraction of original image diagonal",
               "ssim": "native, peak-normalized, data_range=1, Gaussian 11x11 sigma=1.5, population covariance",
               "overall": aggregate(rows), "subsets": {k: aggregate(v) for k, v in sorted(subsets.items())}}
    write_csv(out / "per_image.csv", rows)
    write_csv(out / "by_category.csv", [dict(category=k, **aggregate(v)) for k, v in sorted(categories.items())])
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    plot_examples(rows, pairs, model, size, device, out / "examples.png")
    print(f"{out} | {json.dumps(summary['overall'])}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Evaluate CC, KLD, SIM, spatial EMD and SSIM.")
    parser.add_argument("--checkpoint", type=Path, default=BEST_CHECKPOINT)
    parser.add_argument("--train-root", type=Path, default=TRAIN_ROOT)
    parser.add_argument("--test-root", type=Path, default=TEST_ROOT)
    parser.add_argument("--split", choices=("both", "train", "test", "fit", "val"), default="both")
    parser.add_argument("--out", type=Path, help="Results directory. Defaults to the corresponding run's evaluation directory.")
    parser.add_argument("--save-maps", action="store_true", help="Also export every scored map as a 16-bit PNG.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Batch size must be positive and workers must be nonnegative.")
    device = get_device(args.device)
    model, state = load_model(args.checkpoint, device)
    out = args.out
    if out is None:
        run = args.checkpoint.parent
        if args.checkpoint.resolve() == AUTHOR_WEIGHTS:
            run = BEST_CHECKPOINT.parents[1] / "transalnet_dense_salicon"
        out = run / "evaluation"
    for split in (("train", "test") if args.split == "both" else (args.split,)):
        if split == "test":
            pairs = discover(args.test_root)
            labels = {p.key: "test" for p in pairs}
        else:
            pairs = discover(args.train_root)
            if "split" in state:
                labels = {key: group for group, ids in state["split"].items() for key in ids}
                if {p.key for p in pairs} != labels.keys():
                    raise ValueError("The training root does not match the split saved in this checkpoint.")
                if split in {"fit", "val"}:
                    pairs = [p for p in pairs if labels[p.key] == split]
            else:
                if split in {"fit", "val"}:
                    parser.error("--split fit/val requires a checkpoint with a saved course training split.")
                labels = {p.key: "train" for p in pairs}
        print(f"Evaluating {len(pairs)} {split} images | {state['architecture']} | {args.checkpoint}", flush=True)
        evaluate(model, pairs, state["size"], device, labels, out / split, args)


if __name__ == "__main__":
    main()
