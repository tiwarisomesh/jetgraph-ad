# Autoencoder analysis on the test split: sample reconstructions, per-jet error, energy, residual maps and latent codes.
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from config import AE_CKPT, CHANNELS, FIG_DIR, LATENT, SEED, device
from data import dense, test_idx, y_test
from inference import latent_probe
from models import ConvAE, load_weights

ae = load_weights(ConvAE(LATENT).to(device), AE_CKPT)

# %% sample reconstructions on test jets
rng = np.random.default_rng(SEED)
picks = np.concatenate([rng.choice(np.flatnonzero(y_test == k), 2, replace=False) for k in [0, 1]])

x = dense(test_idx[torch.from_numpy(picks).to(device)])
with torch.no_grad():
    recon = ae(x)
x, recon = x.cpu(), recon.cpu()

fig, ax = plt.subplots(len(picks), 6, figsize=(14, 2.4 * len(picks)))
for r in range(len(picks)):
    ax[r, 0].text(-0.08, 0.5, f'class {y_test[picks[r]]}', transform=ax[r, 0].transAxes, ha='right', va='center')
    for c, name in enumerate(CHANNELS):
        vmax = max(x[r, c].max(), recon[r, c].max()).item()
        for j, (img, kind) in enumerate([(x[r, c], 'original'), (recon[r, c], 'recon')]):
            ax[r, 2 * c + j].imshow(img, vmin=0, vmax=vmax, cmap='magma')
            ax[r, 2 * c + j].axis('off')
            if r == 0:
                ax[r, 2 * c + j].set_title(f'{name}\n{kind}', fontsize=9)
fig.savefig(FIG_DIR / 'reconstructions.png', dpi=150, bbox_inches='tight')
plt.close(fig)

# %% per-jet error and energy reconstruction
ae_train, ae_test, probe_score = latent_probe(ae)
probe_auc = roc_auc_score(y_test, probe_score)

fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
for k in [0, 1]:
    ax[0].hist(ae_test['l1'][y_test == k], bins=60, alpha=0.6, label=f'class {k}')
ax[0].set_xlabel('L1 error on active pixels')
ax[0].set_title(f'per-jet error (AUC {roc_auc_score(y_test, ae_test["l1"]):.3f})', fontsize=10)
ax[0].legend()
for c, name in enumerate(CHANNELS):
    et, ep = ae_test['e_true'][:, c], ae_test['e_pred'][:, c]
    ok = et > 0
    ax[c + 1].hexbin(et[ok], ep[ok], gridsize=60, xscale='log', yscale='log', bins='log', mincnt=1, cmap='viridis')
    lo, hi = min(et[ok].min(), ep[ok].min()), max(et[ok].max(), ep[ok].max())
    ax[c + 1].plot([lo, hi], [lo, hi], 'r--', lw=0.8)
    ax[c + 1].set(xlabel='true jet energy', ylabel='reconstructed', title=name)
fig.tight_layout()
fig.savefig(FIG_DIR / 'ae_error_and_energy.png', dpi=150, bbox_inches='tight')
plt.close(fig)

# %% residual maps and latent space
pca = PCA(2).fit(ae_train['z'])
sub = np.random.default_rng(SEED).choice(len(y_test), min(4000, len(y_test)), replace=False)
pc = pca.transform(ae_test['z'][sub])

fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
for c, name in enumerate(CHANNELS):
    im = ax[c].imshow(ae_test['resid'][c], cmap='magma')
    ax[c].set_title(f'mean |recon - orig|, {name}', fontsize=10)
    ax[c].axis('off')
    fig.colorbar(im, ax=ax[c], fraction=0.046)
sc = ax[3].scatter(pc[:, 0], pc[:, 1], c=y_test[sub], s=3, alpha=0.5, cmap='coolwarm')
ax[3].set(xlabel='PC 1', ylabel='PC 2', title=f'latent PCA (probe AUC {probe_auc:.3f})')
ax[3].legend(*sc.legend_elements(), title='class', loc='best')
fig.tight_layout()
fig.savefig(FIG_DIR / 'ae_residual_and_latent.png', dpi=150, bbox_inches='tight')
plt.close(fig)
