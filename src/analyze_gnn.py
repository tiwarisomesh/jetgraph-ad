# GNN analysis on the test split: training curves, ROC and confusion matrix, robustness, saliency and inference-time k.
import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from config import FIG_DIR, GNN_BATCH, GNN_CKPT, GNN_HIST_FILE, K, SEED, device
from data import make_batches, n_px, nodes, test_idx, y_test
from inference import predict
from models import JetGNN, knn, load_weights

gnn = load_weights(JetGNN().to(device), GNN_CKPT)
score = predict(gnn, test_idx)
auc = roc_auc_score(y_test, score)
acc = float(((score > 0) == y_test).mean())

# training curves
if GNN_HIST_FILE.exists():
    train_loss, val_auc = np.array(json.loads(GNN_HIST_FILE.read_text())).T
    ep = np.arange(1, len(train_loss) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(ep, train_loss)
    ax[0].set(xlabel='epoch', title='train loss')
    ax[1].plot(ep, val_auc)
    ax[1].axvline(1 + int(np.argmax(val_auc)), color='k', ls=':', lw=0.8)
    ax[1].set(xlabel='epoch', title=f'val AUC, best {val_auc.max():.4f}')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'gnn_training.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

# ROC, confusion matrix and score distribution
rng = np.random.default_rng(SEED)
boot = [roc_auc_score(y_test[i], score[i]) for i in (rng.integers(0, len(y_test), len(y_test)) for _ in range(500))]
lo, hi = np.percentile(boot, [2.5, 97.5])
fpr, tpr, _ = roc_curve(y_test, score)
cm = confusion_matrix(y_test, (score > 0).astype(int), normalize='true')

fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].plot(fpr, tpr, label=f'AUC {auc:.4f} [{lo:.4f}, {hi:.4f}]')
ax[0].plot([0, 1], [0, 1], 'k:', lw=0.8)
ax[0].set(xlabel='FPR', ylabel='TPR', title='ROC (95% bootstrap CI)')
ax[0].legend(loc='lower right')

ax[1].imshow(cm, cmap='Blues', vmin=0, vmax=1)
for i in range(2):
    for j in range(2):
        ax[1].text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center')
ax[1].set(xticks=[0, 1], yticks=[0, 1], xlabel='predicted', ylabel='true', title=f'confusion matrix (acc {acc:.3f})')

for k in [0, 1]:
    ax[2].hist(score[y_test == k], bins=60, alpha=0.6, label=f'class {k}')
ax[2].axvline(0, color='k', ls=':', lw=0.8)
ax[2].set(xlabel='logit', title='score distribution')
ax[2].legend()
fig.tight_layout()
fig.savefig(FIG_DIR / 'gnn_roc_cm_scores.png', dpi=150, bbox_inches='tight')
plt.close(fig)

# AUC by jet size and robustness to dropped nodes
n_nodes = n_px[test_idx.cpu().numpy()]
edges = np.quantile(n_nodes, np.linspace(0, 1, 6))
bin_id = np.clip(np.searchsorted(edges, n_nodes, side='right') - 1, 0, 4)
bin_auc = [roc_auc_score(y_test[bin_id == b], score[bin_id == b]) for b in range(5)]
bin_lab = [f'{int(edges[b])}-{int(edges[b + 1])}' for b in range(5)]

fracs = [0.0, 0.1, 0.25, 0.5]
torch.manual_seed(SEED)
drop_auc = [roc_auc_score(y_test, predict(gnn, test_idx, drop=f)) for f in fracs]

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(bin_lab, bin_auc, 'o-')
ax[0].axhline(auc, color='k', ls=':', lw=0.8, label='all jets')
ax[0].set(xlabel='nodes per jet (quintiles)', ylabel='AUC', title='AUC by jet size')
ax[0].legend()
ax[1].plot(fracs, drop_auc, 'o-')
ax[1].set(xlabel='fraction of nodes dropped', ylabel='AUC', title='robustness to missing pixels')
fig.tight_layout()
fig.savefig(FIG_DIR / 'gnn_size_and_dropout.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print('size AUC:', dict(zip(bin_lab, np.round(bin_auc, 4))))
print('drop AUC:', dict(zip(fracs, np.round(drop_auc, 4))))

# saliency of the two most confident correct and wrong test jets
right = np.flatnonzero((score > 0) == y_test)
wrong = np.flatnonzero((score > 0) != y_test)
picks = np.concatenate([
    right[np.argsort(-np.abs(score[right]))[:2]],
    wrong[np.argsort(-np.abs(score[wrong]))[:2]],
])

x, mask = nodes(test_idx[torch.from_numpy(picks).to(device)])
nbr = knn(x, mask, K)
x.requires_grad_(True)
gnn(x, mask, nbr).sum().backward()
sal = x.grad.abs().sum(-1).detach()

fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
for i, a in enumerate(ax):
    n_i = int(mask[i].sum())
    xy = (x[i, :n_i, [1, 0]].detach() * 62 + 62).cpu().numpy()
    nb = nbr[i, :n_i].cpu().numpy()
    edges = np.stack([xy[nb.reshape(-1)], np.repeat(xy, K, axis=0)], 1)
    a.add_collection(LineCollection(edges, colors='k', linewidths=0.25, alpha=0.25))
    sc = a.scatter(xy[:, 0], xy[:, 1], c=sal[i, :n_i].cpu().numpy(), s=6, cmap='inferno')
    a.set(aspect='equal', title=f'true {y_test[picks[i]]} | logit {score[picks[i]]:.2f}')
    a.invert_yaxis()
fig.tight_layout()
fig.savefig(FIG_DIR / 'gnn_saliency.png', dpi=150, bbox_inches='tight')
plt.close(fig)


# test AUC for other k at inference
@torch.no_grad()
def predict_k(k_val):
    out = []
    for b in make_batches(test_idx, GNN_BATCH):
        x, mask = nodes(b)
        out.append(gnn(x, mask, knn(x, mask, k_val)).cpu())
    return roc_auc_score(y_test, torch.cat(out).numpy())


print('Test AUC by inference k:', {k_val: round(predict_k(k_val), 4) for k_val in (4, 8, 16, 32)})
