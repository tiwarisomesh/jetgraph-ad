# Models

Code: `src/models.py`, `src/train_ae.py`, `src/train_gnn.py`, `src/analyze_ae.py`, `src/analyze_gnn.py`, `src/compare.py`. Hyperparameters live in `src/config.py`.

## Convolutional autoencoder (`ConvAE`)

Inputs are `(3, 125, 125)`, zero-padded asymmetrically to `128 x 128` (`1` pixel left/top, `2` right/bottom) so four stride-2 layers divide the grid cleanly. Outputs are cropped back to `125 x 125`.

- **Encoder**: four blocks of `Conv2d(3x3, stride=2, pad=1) -> BatchNorm2d -> LeakyReLU(0.1)` with `32, 64, 128, 256` channels (`128 -> 64 -> 32 -> 16 -> 8`), flattened and projected via `Linear(16384, 128)` to the latent code.
- **Decoder**: `Linear(128, 16384)` reshaped to `(256, 8, 8)`, three blocks of `ConvTranspose2d(4x4, stride=2, pad=1) -> BatchNorm2d -> LeakyReLU(0.1)` down to 32 channels, followed by a final transposed conv to 3 channels and `Softplus` to keep outputs non-negative. The final conv bias is initialized to `-4.0` so reconstructions start near empty instead of flooding the background.

Total size is **5,290,531 parameters**, with ~4.2M sitting in the two `16384 <-> 128` linear bottleneck layers.

**Loss.** Global mean L1 over all pixels plus mean L1 restricted to pixels where the input is non-zero. Because ~96% of pixels are empty, global L1 alone pushes the decoder toward blank images.

**Training.** Unsupervised (no labels), AdamW (`lr=1e-3`, `weight_decay=1e-4`), cosine schedule over 60 epochs, batch size 256 (`drop_last=True`). The checkpoint with lowest validation loss is saved to `checkpoints/cae_best.pt`.

**Metrics and analysis.** `train_ae.py` logs per-channel active-pixel MSE and median relative jet energy error to `results/task1_metrics.json`. `analyze_ae.py` generates test reconstructions (2 jets per class), per-jet L1 error histograms, true vs. reconstructed energy plots, mean spatial residual maps, and a 2D PCA of the latent space. A standardized logistic regression fit on 20,000 training latent vectors serves as a linear probe on the test split.

## EdgeConv jet classifier (`JetGNN`)

Each active pixel becomes a node with the 5 features described in [data.md](data.md). For each jet, `knn` connects every node to its `k = 8` nearest neighbors in the pixel plane using exact Euclidean distances (`torch.cdist` with `compute_mode='donot_use_mm_for_euclid_dist'`), excluding self-loops. Padded positions are masked with `+inf` during neighbor search, and jets with fewer than `k + 1` nodes fall back to self-loops for missing slots.

- **`EdgeConv`**: computes `h_i' = max_j LeakyReLU(LayerNorm(A h_i + B(h_j - h_i)))`, equivalent to a single linear layer over `[h_i, h_j - h_i]`. Projecting nodes before gathering avoids materializing `(B, N, k, 2C)` edge tensors in memory. `LayerNorm` is used over `BatchNorm` so padded nodes cannot corrupt batch statistics.
- **`JetGNN`**: three `EdgeConv` layers (`5 -> 64 -> 64 -> 64`), zeroing masked nodes after every layer. All three layer outputs are concatenated (`192` dims) and passed through `Linear(192, 256) + LeakyReLU(0.1)`, then aggregated with both masked mean and masked max pooling (`512` dims) into an MLP head (`512 -> 128 -> 1`, `LeakyReLU(0.1)`, `Dropout(0.2)`) outputting a single logit.

Total size is **132,801 parameters**. Before and after training, `train_gnn.py` verifies that a jet produces the same logit alone vs. inside a padded batch, and after a random permutation of its nodes.

**Training.** `BCEWithLogitsLoss`, AdamW (`lr=1e-3`, `weight_decay=1e-4`), cosine schedule over 16 epochs, batch size 64. The checkpoint with highest validation AUC is saved to `checkpoints/gnn_best.pt`.

**Analysis** (`analyze_gnn.py`):

- Test ROC with a 95% bootstrap CI (500 resamples), normalized confusion matrix, and logit distributions.
- Test AUC broken down by jet-size quintiles and under random node dropout (`0%, 10%, 25%, 50%`) at inference.
- Input-gradient saliency maps on the 2 most confident correct and 2 most confident wrong test predictions.
- Inference-time `k` sweep (`k = 4, 8, 16, 32`) using the `k = 8` checkpoint without retraining.

## Baselines and fusion

`compare.py` evaluates four test-set models by ROC AUC and background rejection (`1/FPR` at 50% and 80% TPR), writing the table to `results/summary_metrics.json`:

1. `JetGNN` (`k = 8`)
2. `HistGradientBoostingClassifier` on 4 summary features per jet (active pixel count + log-scaled total energy per channel)
3. Standardized logistic regression on `ConvAE` latent codes (fit on 20,000 training jets)
4. Per-jet `ConvAE` active-pixel L1 reconstruction error

It also fits a standardized logistic regression combining the GNN logit and the 128-dim autoencoder latent on the validation split, then reports the fused test AUC alongside the GNN alone.