import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.segmentation import mark_boundaries, slic
from sklearn.linear_model import Ridge
from common import (MEAN, get_device, list_images, load_image, load_labels,
                    load_model, predict_proba)

N_SAMPLES = 1000 # number of perturbed samples
KERNEL_WIDTH = 0.25
TOP_K = 5 # superpixels shown in the last panel
SEED = 0
OUT_DIR = "results/lime"


def segment(image):
    seg = slic(image, n_segments=50, compactness=10,
               sigma=1, start_label=0)
    # Relabel to 0..d-1 in case SLIC skipped a label.
    _, seg = np.unique(seg, return_inverse=True)
    return seg.reshape(image.shape[:2])


def perturb(image, segments, z, fill):
    #Build one image per row of z; superpixels with z_j = 0 get `fill`.
    keep = z[:, segments]  # (N, H, W): 1 where the pixel's superpixel is on
    keep = keep[..., None]
    return keep * image[None] + (1.0 - keep) * fill[None, None, None, :]


def cosine_distance_to_ones(z):
    norms = np.linalg.norm(z, axis=1) * np.sqrt(z.shape[1])
    cos = z.sum(axis=1) / np.maximum(norms, 1e-12)  # z . 1 / (|z| |1|)
    return 1.0 - cos  # an all-zero mask gets distance 1


def lime(model, device, image, target, seed=SEED):
    rng = np.random.default_rng(seed)
    segments = segment(image)
    d = segments.max() + 1

    z = rng.integers(0, 2, size=(N_SAMPLES, d)).astype(np.float32)
    z[0] = 1.0  # the original image
    fill = MEAN.view(3).numpy()
    perturbed = perturb(image, segments, z, fill)
    y = predict_proba(model, perturbed, device)[:, target]

    dist = cosine_distance_to_ones(z)
    weights = np.exp(-(dist ** 2) / KERNEL_WIDTH ** 2)
    surrogate = Ridge()
    surrogate.fit(z, y, sample_weight=weights)
    return dict(segments=segments, coef=surrogate.coef_,
                intercept=surrogate.intercept_, n_superpixels=d)


def top_k_mask(segments, coef):
    top = np.argsort(coef)[::-1][:TOP_K]
    top = top[coef[top] > 0]
    return np.isin(segments, top)


def plot_one(ax_row, image, res, title):
    seg, coef = res["segments"], res["coef"]
    ax_row[0].imshow(image)
    ax_row[0].set_title(title, fontsize=9)

    lim = np.abs(coef).max() + 1e-12
    ax_row[1].imshow(image)
    im = ax_row[1].imshow(coef[seg], cmap="RdBu_r", vmin=-lim,
                          vmax=lim, alpha=0.65)
    ax_row[1].set_title("LIME weights (red = for class)", fontsize=9)
    plt.colorbar(im, ax=ax_row[1], fraction=0.046, pad=0.04)

    mask = top_k_mask(seg, coef)
    shown = image * mask[..., None] + 0.15 * image * (~mask[..., None])
    ax_row[2].imshow(mark_boundaries(shown, mask.astype(int), color=(0, 1, 0)))
    ax_row[2].set_title(f"top {TOP_K} superpixels", fontsize=9)
    for ax in ax_row:
        ax.axis("off")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = get_device()
    model = load_model(device)
    labels = load_labels()
    paths = list_images()

    fig, axes = plt.subplots(len(paths), 3, figsize=(11, 3.4 * len(paths)))
    axes = np.atleast_2d(axes)
    for i, path in enumerate(paths):
        name = os.path.splitext(os.path.basename(path))[0]
        image = load_image(path)
        probs = predict_proba(model, image[None], device)[0]
        target = int(probs.argmax())

        res = lime(model, device, image, target)

        title = f"{name}\npred: {labels[target]} (p={probs[target]:.2f})"
        plot_one(axes[i], image, res, title)

        f1, a1 = plt.subplots(1, 3, figsize=(11, 3.6))
        plot_one(a1, image, res, title)
        f1.tight_layout()
        f1.savefig(os.path.join(OUT_DIR, f"lime_{name}.png"), dpi=120)
        plt.close(f1)

        np.savez(os.path.join(OUT_DIR, f"lime_{name}.npz"),
                 segments=res["segments"], coef=res["coef"],
                 intercept=res["intercept"], target=target)

        print(name, "pred:", labels[target], "superpixels:", res["n_superpixels"])

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "lime_all.png"), dpi=110)
    print("Figures in", OUT_DIR)


if __name__ == "__main__":
    main()
