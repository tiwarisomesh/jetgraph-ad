# Converts the raw quark/gluon HDF5 file to the sparse NPZ used by all other scripts.
import h5py
import numpy as np
from sklearn.model_selection import train_test_split

from config import CHUNK, NPZ_FILE, RAW_FILE

if NPZ_FILE.exists():
    print(NPZ_FILE, 'already exists, nothing to do')
    raise SystemExit

if not RAW_FILE.is_file():
    raise FileNotFoundError(f"Dataset not found: {RAW_FILE}\n")

# convert HDF5 -> sparse
counts, coords_list, vals_list = [], [], []

with h5py.File(RAW_FILE, 'r') as f:
    y = f['y'][:].astype(np.int64)
    for i in range(0, len(y), CHUNK):
        x = f['X_jets'][i:i + CHUNK]
        np.nan_to_num(x, copy=False)
        np.clip(x, 0, None, out=x)

        jet, row, col = np.nonzero((x != 0).any(-1))
        counts.append(np.bincount(jet, minlength=len(x)))
        coords_list.append(np.stack([row, col], 1).astype(np.uint8))
        vals_list.append(x[jet, row, col])
        print(f'{i + len(x)}/{len(y)} jets converted', end='\r')
print()

counts = np.concatenate(counts)
coords_np = np.concatenate(coords_list)
vals_np = np.concatenate(vals_list)
ptr_np = np.concatenate([[0], np.cumsum(counts)])

# split and scale
# 80 / 10 / 10 split (0=train, 1=val, 2=test)
_, rest = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=0)
val_i, test_i = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=0)
split = np.zeros(len(y), dtype=np.int8)
split[val_i] = 1
split[test_i] = 2

train_vals = vals_np[np.repeat(split, counts) == 0]
scale_np = np.array([np.percentile(train_vals[train_vals[:, c] > 0, c], 99) for c in range(3)], dtype=np.float32)

# save
np.savez(NPZ_FILE, ptr=ptr_np, coords=coords_np, values=vals_np, y=y, split=split, scale=scale_np)
print('Saved', NPZ_FILE)
