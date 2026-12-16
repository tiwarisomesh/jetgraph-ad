# Trains the EdgeConv jet classifier, or loads checkpoints/gnn_best.pt if it exists, and evaluates it on the test split.
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from config import GNN_BATCH, GNN_CKPT, GNN_EPOCHS, GNN_HIST_FILE, K, LR, RES_DIR, WEIGHT_DECAY, device, n_gpus
from data import labels, make_batches, nodes, test_idx, train_idx, val_idx, y_test, y_val
from inference import predict
from models import JetGNN, knn, load_weights, unwrap


# permutation and padding invariance check
def check_invariance(model, idx):
    m = unwrap(model).eval()
    x, mask = nodes(idx)
    nbr = knn(x, mask, K)
    n = mask.sum(1)
    j0 = int(torch.nonzero(n > K)[0])
    n0 = int(n[j0])
    x1, m1, nb1 = x[j0:j0 + 1, :n0], mask[j0:j0 + 1, :n0], nbr[j0:j0 + 1, :n0]
    with torch.no_grad():
        alone = m(x1, m1, nb1)
        assert torch.allclose(alone, m(x, mask, nbr)[j0:j0 + 1], atol=1e-3), 'padding invariance failed'
        p = torch.randperm(n0, device=device)
        inv = torch.empty_like(p)
        inv[p] = torch.arange(n0, device=device)
        assert torch.allclose(alone, m(x1[:, p], m1, inv[nb1[0][p]].unsqueeze(0)), atol=1e-3), 'perm invariance failed'


# model
gnn = JetGNN().to(device)
check_invariance(gnn, train_idx[:6])
print('JetGNN params:', sum(p.numel() for p in gnn.parameters()), '| invariance OK')
if n_gpus > 1:
    gnn = nn.DataParallel(gnn)

# train
if GNN_CKPT.exists():
    print('Loading saved JetGNN checkpoint...')
else:
    opt = torch.optim.AdamW(gnn.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=GNN_EPOCHS)
    gnn_hist, best = [], 0.0

    for epoch in range(1, GNN_EPOCHS + 1):
        gnn.train()
        train_loss, n = 0.0, 0
        pbar = tqdm(make_batches(train_idx, GNN_BATCH, shuffle=True), total=int(np.ceil(len(train_idx) / GNN_BATCH)), desc=f'Epoch {epoch}/{GNN_EPOCHS}')
        for b in pbar:
            x, mask = nodes(b)
            loss = F.binary_cross_entropy_with_logits(gnn(x, mask), labels[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_loss += loss.item() * len(b)
            n += len(b)
            pbar.set_postfix(loss=f'{loss.item():.4f}')
        sched.step()

        val_auc = roc_auc_score(y_val, predict(gnn, val_idx))
        gnn_hist.append((train_loss / n, val_auc))
        print(f'Epoch {epoch:2d}/{GNN_EPOCHS} | train {train_loss / n:.4f} | val AUC {val_auc:.4f}')
        if val_auc > best:
            best = val_auc
            torch.save(unwrap(gnn).state_dict(), GNN_CKPT)

    GNN_HIST_FILE.write_text(json.dumps(gnn_hist, indent=1))

load_weights(gnn, GNN_CKPT)

# test
score = predict(gnn, test_idx)
auc = roc_auc_score(y_test, score)
acc = float(((score > 0) == y_test).mean())
check_invariance(gnn, test_idx[:6])
print(f'Test AUC: {auc:.4f} | Accuracy: {acc:.4f}')
(RES_DIR / 'task2_metrics.json').write_text(json.dumps(dict(k=K, test_auc=auc, test_acc=acc), indent=1))
