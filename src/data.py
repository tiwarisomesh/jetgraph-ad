# Importing this module loads the sparse dataset written by prepare_data.py onto the device.
import numpy as np
import torch

from config import NPZ_FILE, SIZE, device

d = np.load(NPZ_FILE)
ptr = torch.from_numpy(d['ptr']).to(device)
coords = torch.from_numpy(d['coords']).to(device)
scale = torch.from_numpy(d['scale']).to(device)
values = torch.log1p(torch.from_numpy(d['values']).to(device) / scale)
y = d['y']
split = d['split']
labels = torch.from_numpy(y).float().to(device)
n_px = ptr.diff().cpu().numpy()

train_idx, val_idx, test_idx = (torch.from_numpy(np.flatnonzero(split == k)).to(device) for k in range(3))
y_val, y_test = y[val_idx.cpu().numpy()], y[test_idx.cpu().numpy()]

assert int(ptr[-1]) == len(coords) and int(coords.max()) < SIZE
assert bool(torch.isfinite(values).all() and (values >= 0).all())


def gather_pixels(idx):
    n = ptr[idx + 1] - ptr[idx]
    jet = torch.repeat_interleave(torch.arange(len(idx), device=device), n)
    slot = torch.arange(int(n.sum()), device=device) - torch.repeat_interleave(n.cumsum(0) - n, n)
    pix = torch.repeat_interleave(ptr[idx], n) + slot
    return jet, slot, pix, n


def dense(idx):
    jet, _, pix, _ = gather_pixels(idx)
    x = torch.zeros(len(idx), SIZE, SIZE, 3, device=device)
    x[jet, coords[pix, 0].long(), coords[pix, 1].long()] = values[pix]
    return x.permute(0, 3, 1, 2).contiguous()


def nodes(idx):
    jet, slot, pix, n = gather_pixels(idx)
    max_n = max(int(n.max()), 1)
    x = torch.zeros(len(idx), max_n, 5, device=device)
    x[jet, slot] = torch.cat([(coords[pix].float() - 62) / 62, values[pix]], 1)
    return x, torch.arange(max_n, device=device)[None] < n[:, None]


def make_batches(idx, bs, shuffle=False, drop_last=False):
    if shuffle:
        idx = idx[torch.randperm(len(idx), device=device)]
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        if drop_last and len(b) < bs:
            break
        yield b