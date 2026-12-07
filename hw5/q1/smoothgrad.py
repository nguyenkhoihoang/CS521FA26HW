import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from common import (get_device, list_images, load_image, load_labels,
                    load_model, normalize, predict_proba)

N_SAMPLES = 200 # number of noisy copies
NOISE_LEVEL = 0.2 # sigma / (max - min of the image), the paper's "20 %"
BATCH_SIZE = 25
SEED = 0
OUT_DIR = "results/smoothgrad"


def gradients(model, device, x, target):
    # x: (B, 3, H, W) in pixel space [0, 1] -> dS_target/dx, same shape.
    # The gradient is taken before the ImageNet normalization.
    x = x.clone().to(device).requires_grad_(True)
    logits = model(normalize(x))
    logits[:, target].sum().backward()
    return x.grad.detach().cpu()


def smoothgrad(model, device, image, target, seed=SEED):
    # M(x) = 1/n * sum_i grad S_c(x + eps_i), eps_i ~ N(0, sigma^2 I)
    gen = torch.Generator().manual_seed(seed)
    x = torch.from_numpy(image).permute(2, 0, 1)[None].float()
    sigma = NOISE_LEVEL * float(x.max() - x.min())
    total = torch.zeros_like(x[0])
    done = 0
    while done < N_SAMPLES:
        b = min(BATCH_SIZE, N_SAMPLES - done)
        noise = torch.randn((b, *x.shape[1:]), generator=gen) * sigma
        total += gradients(model, device, x + noise, target).sum(0)
        done += b
    return (total / N_SAMPLES).numpy(), sigma


def plot_one(ax_row, image, grad, title, map_title):
    # Saliency: |grad| summed over the 3 color channels -> (H, W).
    sal = np.abs(grad).sum(axis=0)
    # Display as in the paper: clip at the 99th percentile, scale to [0, 1].
    hi = np.percentile(sal, 99)
    shown = np.clip(sal / (hi + 1e-12), 0, 1)

    ax_row[0].imshow(image)
    ax_row[0].set_title(title, fontsize=9)
    ax_row[1].imshow(image)
    ax_row[1].imshow(shown, cmap="inferno", alpha=0.6)
    ax_row[1].set_title(map_title, fontsize=9)
    for ax in ax_row:
        ax.axis("off")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = get_device()
    model = load_model(device)
    labels = load_labels()
    paths = list_images()

    map_title = f"SmoothGrad (n={N_SAMPLES}, noise {NOISE_LEVEL:.0%})"
    fig, axes = plt.subplots(len(paths), 2, figsize=(7, 3.4 * len(paths)))
    axes = np.atleast_2d(axes)
    for i, path in enumerate(paths):
        name = os.path.splitext(os.path.basename(path))[0]
        image = load_image(path)
        probs = predict_proba(model, image[None], device)[0]
        target = int(probs.argmax())

        sg, sigma = smoothgrad(model, device, image, target)
        # Plain gradient: the same computation with n = 1 and sigma = 0.
        x = torch.from_numpy(image).permute(2, 0, 1)[None].float()
        vg = gradients(model, device, x, target)[0].numpy()

        title = f"{name}\npred: {labels[target]} (p={probs[target]:.2f})"
        plot_one(axes[i], image, sg, title, map_title)

        f1, a1 = plt.subplots(1, 2, figsize=(7, 3.6))
        plot_one(a1, image, sg, title, map_title)
        f1.tight_layout()
        f1.savefig(os.path.join(OUT_DIR, f"smoothgrad_{name}.png"), dpi=120)
        plt.close(f1)

        f2, a2 = plt.subplots(1, 3, figsize=(10.5, 3.6))
        plot_one(a2[[0, 1]], image, vg, title, "plain gradient")
        plot_one(a2[[0, 2]], image, sg, title, map_title)
        f2.tight_layout()
        f2.savefig(os.path.join(OUT_DIR, f"plain_vs_smoothgrad_{name}.png"),
                   dpi=120)
        plt.close(f2)

        np.savez(os.path.join(OUT_DIR, f"smoothgrad_{name}.npz"),
                 smoothgrad=sg, plain=vg, target=target, sigma=sigma)

        print(name, "pred:", labels[target], "sigma:", round(sigma, 3))

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "smoothgrad_all.png"), dpi=110)
    print("Figures in", OUT_DIR)


if __name__ == "__main__":
    main()
