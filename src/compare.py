# Compares the GNN with the baselines on the test split and fuses the GNN score with the autoencoder latent code.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve

from config import AE_CKPT, FIG_DIR, GNN_CKPT, K, LATENT, RES_DIR, SEED, device
from data import ptr, scale, test_idx, train_idx, val_idx, values, y, y_test, y_val
from inference import ae_pass, latent_probe, linear_probe, predict
from models import ConvAE, JetGNN, load_weights

# model scores
ae = load_weights(ConvAE(LATENT).to(device), AE_CKPT)
gnn = load_weights(JetGNN().to(device), GNN_CKPT)
_, ae_test, probe_score = latent_probe(ae)
score = predict(gnn, test_idx)

# gradient boosting baseline
jet_of_pixel = torch.repeat_interleave(torch.arange(len(y), device=device), ptr.diff())
energy = torch.zeros(len(y), 3, device=device).index_add_(0, jet_of_pixel, torch.expm1(values) * scale)
feats = torch.cat([ptr.diff().float()[:, None], torch.log1p(energy / scale)], 1).cpu().numpy()
del jet_of_pixel, energy

tr_np, te_np = train_idx.cpu().numpy(), test_idx.cpu().numpy()
gb_score = HistGradientBoostingClassifier(random_state=SEED).fit(feats[tr_np], y[tr_np]).predict_proba(feats[te_np])[:, 1]

# comparison
scores = {
    f'GNN (EdgeConv, k={K})': score,
    'GBDT on pixel count + energies': gb_score,
    'AE latent + logistic regression': probe_score,
    'AE reconstruction error': ae_test['l1'],
}


def rejection(y_true, s, eff):
    fpr, tpr, _ = roc_curve(y_true, s)
    return 1 / max(fpr[np.searchsorted(tpr, eff)], 1e-6)


summary = pd.DataFrame({
    name: dict(auc=roc_auc_score(y_test, s), **{f'rej@tpr{e}': rejection(y_test, s, e) for e in (0.5, 0.8)})
    for name, s in scores.items()
}).T
print(summary.round(3))
summary.to_json(RES_DIR / 'summary_metrics.json', indent=1)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name, s in scores.items():
    fpr, tpr, _ = roc_curve(y_test, s)
    ax[0].plot(fpr, tpr, label=f'{name} ({roc_auc_score(y_test, s):.3f})')
    ax[1].plot(fpr, tpr)
ax[0].plot([0, 1], [0, 1], 'k:', lw=0.8)
ax[0].set(xlabel='FPR', ylabel='TPR', title='ROC (test)')
ax[0].legend(loc='lower right', fontsize=8)
ax[1].set(xscale='log', xlim=(1e-3, 1), xlabel='FPR', title='ROC (log x)')
fig.tight_layout()
fig.savefig(FIG_DIR / 'model_comparison_roc.png', dpi=150, bbox_inches='tight')
plt.close(fig)

# fusion of GNN score and AE latent
ae_val = ae_pass(ae, val_idx)
val_gnn = predict(gnn, val_idx)
X_val_stack = np.column_stack([val_gnn, ae_val['z']])
X_test_stack = np.column_stack([score, ae_test['z']])

fusion = linear_probe().fit(X_val_stack, y_val)
fusion_auc = roc_auc_score(y_test, fusion.decision_function(X_test_stack))
print(f'GNN alone AUC: {roc_auc_score(y_test, score):.4f} | GNN + AE latent fusion AUC: {fusion_auc:.4f}')
