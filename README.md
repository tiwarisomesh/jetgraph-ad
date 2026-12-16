# JetGraph-AD
 
Quark/gluon jet reconstruction and classification on CMS Open Data (`139,306` jets, `125 x 125 x 3` calorimeter images across Tracks, ECAL, and HCAL).
 
Jets are modeled in two representations:
1. **Task 1 — Dense images (`ConvAE`)**: a convolutional autoencoder (`5.29M` params, `128`-dim latent) trained without labels on log-scaled jet images.
2. **Task 2 — Sparse point-cloud graphs (`JetGNN`)**: a 3-layer EdgeConv GNN (`132.8k` params, `k = 8` nearest neighbors) operating only on active pixels (~4% of each grid, mean 681 nodes/jet).
 
Built for the common tasks of the ML4Sci [GENIE](https://ml4sci.org/gsoc/2026/proposal_GENIE1.html) project (GSoC 2026), targeting graph-based anomaly detection with contrastive learning.

## Results
 
Quark vs gluon on the test split (13,931 jets), class 1 as the positive class. `1/FPR` is the background rejection at the given signal efficiency (TPR).
 
| model | Test AUC | 1/FPR at TPR 0.5 | 1/FPR at TPR 0.8 |
|---|---|---|---|
| EdgeConv GNN (k = 8) | 0.792 | 8.39 | 2.75 |
| Gradient boosting on pixel count and channel energies | 0.711 | 4.72 | 1.93 |
| Autoencoder latent + logistic regression | 0.684 | 4.08 | 1.75 |
| Autoencoder reconstruction error | 0.525 | 2.17 | 1.23 |
 
The GNN reaches an accuracy of 0.717. The autoencoder is trained without labels, the two autoencoder rows only use labels afterwards to score its latent code and its reconstruction error.

## Layout
 
```
├── src/
│   ├── run.py          # runs all stages in sequence
│   ├── config.py       # hyperparameters, paths, seed, device setup
│   ├── data.py         # sparse GPU tensor loader, dense() and nodes() builders
│   ├── models.py       # ConvAE, EdgeConv, JetGNN, k-NN
│   ├── inference.py    # shared prediction and latent-probe helpers
│   ├── prepare_data.py # local raw HDF5 -> sparse data/qg.npz
│   ├── eda.py          # dataset summary and exploratory plots
│   ├── train_ae.py     # autoencoder training and test evaluation
│   ├── analyze_ae.py   # autoencoder diagnostics and plots
│   ├── train_gnn.py    # GNN training, invariance checks, test evaluation
│   ├── analyze_gnn.py  # GNN diagnostics, robustness, saliency, k-sweep
│   └── compare.py      # baseline comparison and GNN+AE fusion
├── docs/
│   ├── data.md         # raw HDF5 layout, channel order, sparse format, scaling
│   └── model.md        # architectures, losses, training details
├── checkpoints/        # cae_best.pt, gnn_best.pt
├── results/            # JSON histories and test metrics
├── figures/            # generated PNG plots
└── data/               # raw HDF5 and sparse qg.npz (gitignored)
```
 
| file | purpose |
|---|---|
| `config.py` | hyperparameters, paths, seed, device |
| `data.py` | sparse jets on the device, dense images, graph node tensors, batching |
| `models.py` | `ConvAE`, `EdgeConv`, `JetGNN`, k-NN |
| `inference.py` | prediction and latent-code helpers shared by the analysis scripts |
| `prepare_data.py` | convert the local raw HDF5 file to the sparse `data/qg.npz` |
| `eda.py` | value distributions, mean jets, example jet graphs |
| `train_ae.py` | train the autoencoder, test metrics |
| `analyze_ae.py` | reconstructions, per-jet error, energy, residual maps, latent space |
| `train_gnn.py` | train the GNN, test AUC and accuracy |
| `analyze_gnn.py` | ROC, confusion matrix, jet size and dropout robustness, saliency, inference-time k |
| `compare.py` | GNN against the baselines, fusion of GNN score and autoencoder latent |
 
## Usage
 
The raw data is not downloaded automatically. Before running, place `quark-gluon_data-set_n139306.hdf5` in `data/` at the repo root.

```bash
mkdir -p data
pip install -r requirements.txt
python src/run.py
```
Or run individual stages from anywhere (paths resolve relative to the repo root):
```bash
python src/prepare_data.py   # build sparse data/qg.npz from the local HDF5
python src/eda.py            # channel distributions, mean jet images, sample graphs
python src/train_ae.py       # train/load ConvAE and write task1_metrics.json
python src/analyze_ae.py     # reconstructions, energy scatter, residual maps, latent PCA
python src/train_gnn.py      # train/load JetGNN, check invariance, write task2_metrics.json
python src/analyze_gnn.py    # ROC/CM, jet-size & dropout checks, saliency, k-sweep
python src/compare.py        # GBDT + AE baselines, ROC comparison, GNN+AE fusion
```
 
The hyperparameters are constants in `config.py`. The training scripts skip training when their checkpoint exists; they load it and run the evaluation. To retrain, delete `checkpoints/cae_best.pt` or `checkpoints/gnn_best.pt`. 

## Documentation
- [docs/data.md](docs/data.md): the raw file, the sparse format, split and scaling
- [docs/model.md](docs/model.md): architectures, losses, training and evaluation
 
## References
 
- ML4Sci GENIE project: <https://ml4sci.org/gsoc/2026/proposal_GENIE1.html>
- GLADC, Luo et al., Scientific Reports 2022: <https://doi.org/10.1038/s41598-022-22086-3>
- Graph Generative Models for Fast Detector Simulations in High Energy Physics, Hariri et al. 2021: <https://arxiv.org/abs/2104.01725>
- CMS Open Data jet images: <https://arxiv.org/abs/1910.07029>
