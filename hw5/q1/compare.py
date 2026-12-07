import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau, spearmanr

import lime_explain
import smoothgrad
from common import (MEAN, SAMPLES_DIR, get_device, load_image, load_labels,
                    load_model, predict_proba)

LIME_DIR = "results/lime"
SG_DIR = "results/smoothgrad"
OUT_CSV = "results/compare.csv"
FIG_DIR = "results/side_by_side"

HEADER = ["image", "n_superpixels",
          "tau_sum", "rho_sum", "tau_mean", "rho_mean",
          "tau_grad_dx", "rho_grad_dx", "tau_abs_w_sum", "rho_abs_w_sum",
          "top5_overlap_sum", "top5_overlap_grad_dx"]


def per_superpixel(values, segments):
    d = segments.max() + 1
    total = np.bincount(segments.ravel(), weights=values.ravel(), minlength=d)
    size = np.bincount(segments.ravel(), minlength=d)
    return total, total / size


def top_overlap(a, b, k=5):
    return len(set(np.argsort(a)[::-1][:k]) & set(np.argsort(b)[::-1][:k]))


def load_results(lime_dir, sg_dir):
    """Yield (name, image, lime, sg) for every image with saved results."""
    for path in sorted(glob.glob(os.path.join(lime_dir, "lime_*.npz"))):
        name = os.path.basename(path)[len("lime_"):-len(".npz")]
        lime = np.load(path)
        sg = np.load(os.path.join(sg_dir, f"smoothgrad_{name}.npz"))
        assert int(lime["target"]) == int(sg["target"]), name
        image = load_image(os.path.join(SAMPLES_DIR, f"{name}.JPEG"))
        yield name, image, lime, sg


def superpixel_scores(image, lime, sg):
    """SmoothGrad scores on the LIME superpixels: sum, mean and grad * (x - b)."""
    seg, grad = lime["segments"], sg["smoothgrad"]  # grad: (3, H, W)
    sg_sum, sg_mean = per_superpixel(np.abs(grad).sum(0), seg)
    delta = image.transpose(2, 0, 1) - MEAN.view(3, 1, 1).numpy()
    taylor, _ = per_superpixel((grad * delta).sum(0), seg)
    return sg_sum, sg_mean, taylor


def compare_row(name, image, lime, sg):
    """One CSV row: rank correlations and top-5 overlaps for one image."""
    w = lime["coef"]
    sg_sum, sg_mean, taylor = superpixel_scores(image, lime, sg)
    row = [name, len(w)]
    for s in (sg_sum, sg_mean, taylor):
        row += [kendalltau(w, s)[0], spearmanr(w, s)[0]]
    row += [kendalltau(np.abs(w), sg_sum)[0], spearmanr(np.abs(w), sg_sum)[0]]
    row += [top_overlap(w, sg_sum), top_overlap(w, taylor)]
    return row


def write_csv(rows, out):
    mean = np.mean([r[2:10] for r in rows], axis=0)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for r in rows:
            writer.writerow(r[:2] + [f"{v:.4f}" for v in r[2:10]] + r[10:])
        writer.writerow(["mean", ""] + [f"{v:.4f}" for v in mean] + ["", ""])


def plot_row(axes, image, lime, sg, title):
    # axes: [original, LIME weights, LIME top-k, SmoothGrad]
    lime_explain.plot_one(axes[:3], image, lime, title)
    smoothgrad.plot_one([axes[0], axes[3]], image, sg["smoothgrad"], title,
                        "SmoothGrad")


def save_figures(results, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    labels = load_labels()
    device = get_device()
    model = load_model(device)
    fig, axes = plt.subplots(len(results), 4, figsize=(14, 3.4 * len(results)))
    axes = np.atleast_2d(axes)
    for ax_row, (name, image, lime, sg) in zip(axes, results):
        target = int(lime["target"])
        p = predict_proba(model, image[None], device)[0][target]
        title = f"{name}\npred: {labels[target]} (p={p:.2f})"
        plot_row(ax_row, image, lime, sg, title)

        f1, a1 = plt.subplots(1, 4, figsize=(14, 3.6))
        plot_row(a1, image, lime, sg, title)
        f1.tight_layout()
        f1.savefig(os.path.join(fig_dir, f"side_by_side_{name}.png"), dpi=120)
        plt.close(f1)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "side_by_side_all.png"), dpi=110)
    plt.close(fig)


def main():
    results = list(load_results(LIME_DIR, SG_DIR))
    write_csv([compare_row(*r) for r in results], OUT_CSV)
    save_figures(results, FIG_DIR)
    print(f"Written to {OUT_CSV}; figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
