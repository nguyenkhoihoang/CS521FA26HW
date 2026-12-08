import json, os, math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import datasets

OUT = os.path.dirname(os.path.abspath(__file__))
DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0); np.random.seed(0)

WIDTHS = list(range(2, 11)) # m = 2..10: fewer (or equal) dims than the 10 digit features

def load(train):
    ds = datasets.MNIST(os.path.join(OUT, "data"), train=train, download=True)
    x = ds.data.float().div(255.).view(-1, 784)
    return x.to(DEV), ds.targets.to(DEV)
Xtr, Ytr = load(True); Xte, Yte = load(False)

class MLP(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.l1, self.l2, self.l3 = nn.Linear(784, 512), nn.Linear(512, 256), nn.Linear(256, m)
        self.out = nn.Linear(m, 10)
    def hidden(self, x): # bottleneck activations
        return F.relu(self.l3(F.relu(self.l2(F.relu(self.l1(x))))))
    def forward(self, x):
        return self.out(self.hidden(x))

def train_mlp(m, epochs=15, bs=256):
    torch.manual_seed(m)
    net = MLP(m).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * math.ceil(len(Xtr) / bs))
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr), device=DEV)
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(net(Xtr[idx]), Ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net

results, A2 = {}, None
for m in WIDTHS:
    net = train_mlp(m).eval()
    with torch.no_grad():
        acc = (net(Xte).argmax(-1) == Yte).float().mean().item()
        if m == 2:
            A2 = net.hidden(Xte).cpu().numpy()
    results[m] = dict(test_acc=acc, n_params=sum(p.numel() for p in net.parameters()))
    print(m, results[m])

json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=2)

plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
digit_cmap = plt.cm.tab10
y = Yte.cpu().numpy()
fig, ax = plt.subplots(1, 3, figsize=(13, 4), gridspec_kw=dict(width_ratios=[1, 1.15, 1]))

# (a) accuracy vs bottleneck width: 10 class features in m < 10 dimensions
ax[0].plot(WIDTHS, [100 * results[m]["test_acc"] for m in WIDTHS], "o-", color="k")
ax[0].set(xlabel="bottleneck width m", ylabel="test accuracy (%)", xticks=WIDTHS,
          title="(a) accuracy vs. bottleneck width")

# (b) m = 2 bottleneck activations: ten digit features in 2 neurons
# (c) zoom near origin
ZOOM = 50
six_at_origin = (A2[y == 6].sum(1) == 0).mean() # most 6s: both neurons silent
for c in range(10):
    s = A2[y == c][:400]; mu = A2[y == c].mean(0)
    label = f"{c}  ({100 * six_at_origin:.0f}% at origin)" if c == 6 else str(c)
    for a in ax[1:]:
        a.scatter(s[:, 0], s[:, 1], s=3, color=digit_cmap(c), alpha=.5)
        a.plot([0, mu[0]], [0, mu[1]], color=digit_cmap(c), lw=2, label=label)
ax[2].scatter([0], [0], s=60, color=digit_cmap(6), edgecolor="k", zorder=5)
ax[1].add_patch(plt.Rectangle((0, 0), ZOOM, ZOOM, fill=False, ls="--", lw=.8))
ax[1].set(xlabel="neuron 0", ylabel="neuron 1", title="(b) m = 2: ten digits in 2 neurons")
ax[2].set(xlim=(-2, ZOOM), ylim=(-2, ZOOM), xlabel="neuron 0", ylabel="neuron 1",
          title="(c) zoom near the origin (dashed box)")
ax[2].legend(title="digit", loc="center left", bbox_to_anchor=(1.02, .5), frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_superposition.png")); plt.close(fig)
print("done")
