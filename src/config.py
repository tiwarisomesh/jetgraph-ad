from pathlib import Path

import numpy as np
import torch

SEED = 42
CHUNK = 12800
LR = 1e-3
WEIGHT_DECAY = 1e-4

LATENT = 128
AE_BATCH = 256
AE_EPOCHS = 60

GNN_BATCH = 64
K = 8
GNN_EPOCHS = 16

CHANNELS = ['Tracks', 'ECAL', 'HCAL']
SIZE = 125

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
CKPT_DIR = ROOT / 'checkpoints'
RES_DIR = ROOT / 'results'
FIG_DIR = ROOT / 'figures'

for p in (DATA_DIR, CKPT_DIR, RES_DIR, FIG_DIR):
    p.mkdir(parents=True, exist_ok=True)

RAW_FILE = DATA_DIR / 'quark-gluon_data-set_n139306.hdf5'
NPZ_FILE = DATA_DIR / 'qg.npz'
AE_CKPT = CKPT_DIR / 'cae_best.pt'
GNN_CKPT = CKPT_DIR / 'gnn_best.pt'
AE_HIST_FILE = RES_DIR / 'cae_history.json'
GNN_HIST_FILE = RES_DIR / 'gnn_history.json'

torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
n_gpus = torch.cuda.device_count()
print(f'device: {device} | gpus: {n_gpus}', torch.cuda.get_device_name(0) if n_gpus else '')