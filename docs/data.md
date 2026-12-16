# Data

Code: `src/prepare_data.py`, `src/data.py`.

## Raw file

The dataset was downloaded from the test link for https://ml4sci.org/gsoc/2026/proposal_GENIE1.html. `quark-gluon_data-set_n139306.hdf5` contains 139,306 jets across four datasets:

| Key | Shape | Dtype | Notes |
| --- | --- | --- | --- |
| `X_jets` | `(139306, 125, 125, 3)` | `float32` | Calorimeter and track images |
| `y` | `(139306,)` | `float32` | Binary labels (`0` / `1`) |
| `pt` | `(139306,)` | `float32` | Unused |
| `m0` | `(139306,)` | `float32` | Unused |

The classes are evenly balanced (69,653 jets each). Nothing in the code assumes which label is quark vs. gluon; all plots and metrics refer to class 0 and class 1. The channels are stored as **Tracks, ECAL, HCAL** (`CHANNELS` in `src/config.py`).

## Sparse archive (`data/qg.npz`)

Jets are mostly empty: on average 681 pixels (~4.4% of 15,625) are non-zero in at least one channel, with 1,459 at the 99.9th percentile and 2,042 max. Storing all 139,306 dense `float32` images in RAM would take ~26 GB, so `prepare_data.py` streams the HDF5 file in chunks of 12,800 jets and saves only active pixels in CSR format. NaNs are replaced with 0 and negative values are clipped to 0 before saving so `log1p` is always well-defined.

| Array | Dtype | Description |
| --- | --- | --- |
| `ptr` | `int64` | Prefix sum of active pixels; jet `j` spans `ptr[j]:ptr[j+1]` |
| `coords` | `uint8` | `(row, col)` indices for each active pixel |
| `values` | `float32` | Raw non-negative values across the 3 channels |
| `y` | `int64` | Class label per jet |
| `split` | `int8` | `0` = train, `1` = val, `2` = test |
| `scale` | `float32` | Per-channel 99th percentile scale factor |

## Split and scaling

- **Split**: stratified 80 / 10 / 10 (`random_state=0`) giving 111,444 train, 13,931 validation, and 13,931 test jets.
- **Scaling**: `scale` is the 99th percentile of positive values per channel, computed strictly on the training split. Model inputs are transformed as `log1p(x / scale)` on load. Per-channel scaling aligns the different detector ranges, and the log compresses heavy high-energy tails.

## In-memory batching

Importing `src/data.py` loads `data/qg.npz` onto the target device once, runs basic integrity checks (`ptr[-1] == len(coords)`, coordinates in bounds, finite non-negative values), and exposes two batch builders:

- `dense(idx)`: scatters active pixels into a `(B, 3, 125, 125)` tensor for the CNN autoencoder.
- `nodes(idx)`: packs each jet's active pixels into a padded `(B, N, 5)` node tensor with a `(B, N)` boolean mask for the GNN. Each node carries centered coordinates `(row - 62) / 62`, `(col - 62) / 62` (jet center is at pixel 62) plus the three normalized channel values.
