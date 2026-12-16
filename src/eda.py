# Exploratory plots: pixel value distributions, mean jet images and example jet graphs.
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection

from config import CHANNELS, FIG_DIR, K, device
from data import dense, n_px, nodes, split, train_idx, values, y
from models import knn

# dataset summary
print(f'{len(y)} jets | train/val/test: {np.bincount(split)} | class balance: {np.bincount(y) / len(y)}')
print(f'active pixels/jet: mean {n_px.mean():.0f}, p99.9 {np.percentile(n_px, 99.9):.0f}, max {n_px.max()}')

# pixel values and active pixels per jet
fig, ax = plt.subplots(1, 4, figsize=(16, 3.2))
for c, name in enumerate(CHANNELS):
    v = values[::50, c]
    ax[c].hist(v[v > 0].cpu().numpy(), bins=80)
    ax[c].set_yscale('log')
    ax[c].set_title(f'{name}: log1p(x/scale)')
for k in [0, 1]:
    ax[3].hist(n_px[y == k], bins=60, alpha=0.6, label=f'class {k}')
ax[3].set_title('active pixels per jet')
ax[3].legend()
fig.tight_layout()
fig.savefig(FIG_DIR / 'eda_values.png', dpi=150)
plt.close(fig)

# mean jet per class
sel = train_idx[:4000]
sel_y = y[sel.cpu().numpy()]
fig, ax = plt.subplots(2, 3, figsize=(11, 7))
for k in [0, 1]:
    ids = sel[torch.from_numpy(sel_y == k).to(device)]
    mean_img = sum(dense(b).sum(0) for b in ids.split(500)).cpu().numpy() / len(ids)
    for c, name in enumerate(CHANNELS):
        ax[k, c].imshow(mean_img[c], cmap='magma')
        ax[k, c].set_title(f'class {k} mean, {name}')
        ax[k, c].axis('off')
fig.tight_layout()
fig.savefig(FIG_DIR / 'eda_mean_jets.png', dpi=150)
plt.close(fig)

# jet graphs
fig, ax = plt.subplots(1, 2, figsize=(9, 4.5))
for a, k in zip(ax, [0, 1]):
    j = train_idx[np.flatnonzero(y[train_idx.cpu().numpy()] == k)[0]]
    x, mask = nodes(j.view(1))
    nbr = knn(x, mask, K)[0].cpu().numpy()
    xy = (x[0][:, [1, 0]] * 62 + 62).cpu().numpy()
    edges = np.stack([xy[nbr.reshape(-1)], np.repeat(xy, K, axis=0)], 1)
    a.add_collection(LineCollection(edges, colors='k', linewidths=0.3, alpha=0.3))
    a.scatter(xy[:, 0], xy[:, 1], c=x[0][:, 2:].sum(1).cpu(), s=4, cmap='viridis')
    a.set_aspect('equal')
    a.invert_yaxis()
    a.set_title(f'class {k} jet, {len(xy)} nodes, k={K}')
fig.savefig(FIG_DIR / 'graphs.png', dpi=150, bbox_inches='tight')
plt.close(fig)
