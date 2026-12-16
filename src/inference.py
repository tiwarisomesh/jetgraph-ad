import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import GNN_BATCH, SEED, SIZE, device
from data import dense, make_batches, nodes, scale, test_idx, train_idx, y
from models import unwrap


def linear_probe():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


@torch.no_grad()
def predict(model, idx, drop=0.0):
    model.eval()
    scores = []
    for b in make_batches(idx, GNN_BATCH):
        x, mask = nodes(b)
        if drop > 0:
            mask = mask & (torch.rand(mask.shape, device=device) >= drop)
        scores.append(model(x, mask).cpu())
    return torch.cat(scores).numpy()


@torch.no_grad()
def ae_pass(ae, idx):
    ae.eval()
    enc = unwrap(ae).encode
    s = scale.view(1, 3, 1, 1)
    lat, l1, e_true, e_pred = [], [], [], []
    resid = torch.zeros(3, SIZE, SIZE, device=device)
    for b in make_batches(idx, 512):
        x = dense(b)
        r = ae(x)
        err = (r - x).abs()
        sig = (x > 0).float()
        lat.append(enc(x).cpu())
        l1.append(((err * sig).sum((1, 2, 3)) / sig.sum((1, 2, 3)).clamp(min=1)).cpu())
        e_true.append((torch.expm1(x) * s).sum((2, 3)).cpu())
        e_pred.append((torch.expm1(r) * s).sum((2, 3)).cpu())
        resid += err.sum(0)
    return dict(
        z=torch.cat(lat).numpy(), l1=torch.cat(l1).numpy(),
        e_true=torch.cat(e_true).numpy(), e_pred=torch.cat(e_pred).numpy(),
        resid=(resid / len(idx)).cpu().numpy(),
    )


def latent_probe(ae):
    # logistic regression on the latent codes of 20000 train jets, scored on the test jets
    rng = np.random.default_rng(SEED)
    probe_idx = train_idx[torch.from_numpy(rng.choice(len(train_idx), min(20000, len(train_idx)), replace=False)).to(device)]
    ae_train, ae_test = ae_pass(ae, probe_idx), ae_pass(ae, test_idx)
    probe = linear_probe().fit(ae_train['z'], y[probe_idx.cpu().numpy()])
    return ae_train, ae_test, probe.decision_function(ae_test['z'])
