# Trains the convolutional autoencoder, or loads checkpoints/cae_best.pt if it exists, and evaluates it on the test split.
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config import (AE_BATCH, AE_CKPT, AE_EPOCHS, AE_HIST_FILE, CHANNELS, FIG_DIR, LATENT, LR, RES_DIR,
                    WEIGHT_DECAY, device, n_gpus)
from data import dense, make_batches, scale, test_idx, train_idx, val_idx
from models import ConvAE, load_weights, unwrap


# loss and metrics
def ae_loss(recon, x):
    err = (recon - x).abs()
    sig = (x > 0).float()
    return err.mean() + (err * sig).sum() / sig.sum().clamp(min=1)


@torch.no_grad()
def evaluate_ae(model, idx):
    model.eval()
    s = scale.view(1, 3, 1, 1)
    sq_sum = torch.zeros(3, device=device)
    n_sum = torch.zeros(3, device=device)
    energy_err = []
    for b in make_batches(idx, 512):
        x = dense(b)
        r = model(x)
        sig = x > 0
        sq_sum += ((r - x) ** 2 * sig).sum((0, 2, 3))
        n_sum += sig.sum((0, 2, 3))
        e_true = (torch.expm1(x) * s).sum((2, 3))
        e_pred = (torch.expm1(r) * s).sum((2, 3))
        err = (e_pred - e_true).abs() / e_true.clamp(min=1e-12)
        energy_err.append(err.masked_fill(e_true <= 0, float('nan')).cpu())
    return pd.DataFrame({
        'mse_active': (sq_sum / n_sum).cpu().numpy(),
        'energy_err': np.nanmedian(torch.cat(energy_err).numpy(), axis=0),
    }, index=CHANNELS)


# model
ae = ConvAE(LATENT).to(device)
print(f'ConvAE params: {sum(p.numel() for p in ae.parameters()):,}')
if n_gpus > 1:
    ae = nn.DataParallel(ae)

# train
if AE_CKPT.exists():
    print('Loading saved ConvAE checkpoint...')
    hist = json.loads(AE_HIST_FILE.read_text()) if AE_HIST_FILE.exists() else []
else:
    opt = torch.optim.AdamW(ae.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=AE_EPOCHS)
    hist, best = [], float('inf')

    for epoch in range(1, AE_EPOCHS + 1):
        ae.train()
        train_loss, n = 0.0, 0
        for b in make_batches(train_idx, AE_BATCH, shuffle=True, drop_last=True):
            x = dense(b)
            loss = ae_loss(ae(x), x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_loss += loss.item() * len(b)
            n += len(b)
        sched.step()

        ae.eval()
        with torch.no_grad():
            val_loss = sum(
                ae_loss(ae(x), x).item() * len(x)
                for x in (dense(b) for b in make_batches(val_idx, 512))
            ) / len(val_idx)
        hist.append((train_loss / n, val_loss))
        if epoch % 5 == 0 or epoch == 1:
            print(f'epoch {epoch:2d}/{AE_EPOCHS} | train {train_loss / n:.5f} | val {val_loss:.5f}')
        if val_loss < best:
            best = val_loss
            torch.save(unwrap(ae).state_dict(), AE_CKPT)

    AE_HIST_FILE.write_text(json.dumps(hist, indent=1))

load_weights(ae, AE_CKPT)

# loss curve
if hist:
    pd.DataFrame(hist, columns=['train', 'val'], index=range(1, len(hist) + 1)).plot(
        logy=True, xlabel='epoch', ylabel='loss', figsize=(5.5, 3.6)
    )
    plt.savefig(FIG_DIR / 'loss_curve.png', dpi=150, bbox_inches='tight')
    plt.close()

# test metrics
res = evaluate_ae(ae, test_idx)
print(res.round(5))
res.to_json(RES_DIR / 'task1_metrics.json', indent=1)
