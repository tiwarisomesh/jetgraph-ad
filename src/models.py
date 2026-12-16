import torch
import torch.nn as nn
import torch.nn.functional as F

from config import K, device


def unwrap(m):
    return m.module if isinstance(m, nn.DataParallel) else m


def load_weights(model, path):
    if not path.exists():
        raise FileNotFoundError(f'Checkpoint not found: {path}. Run the corresponding training script first.')
    unwrap(model).load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


def down(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.BatchNorm2d(o), nn.LeakyReLU(0.1))


def up(i, o):
    return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.LeakyReLU(0.1))


class ConvAE(nn.Module):
    def __init__(self, latent):
        super().__init__()
        self.enc = nn.Sequential(
            down(3, 32), down(32, 64), down(64, 128), down(128, 256),
            nn.Flatten(), nn.Linear(256 * 8 * 8, latent)
        )
        self.fc = nn.Linear(latent, 256 * 8 * 8)
        last = nn.ConvTranspose2d(32, 3, 4, 2, 1)
        nn.init.constant_(last.bias, -4.0)  # start near-empty
        self.dec = nn.Sequential(up(256, 128), up(128, 64), up(64, 32), last, nn.Softplus())

    def encode(self, x):
        return self.enc(F.pad(x, (1, 2, 1, 2)))  # 125 -> 128

    def forward(self, x):
        out = self.dec(self.fc(self.encode(x)).view(-1, 256, 8, 8))
        return out[:, :, 1:126, 1:126]


@torch.no_grad()
def knn(x, mask, k):
    pos = x[..., :2] * 62
    N = pos.shape[1]
    dist = torch.cdist(pos, pos, compute_mode='donot_use_mm_for_euclid_dist').masked_fill(~mask[:, None, :], float('inf'))
    dist.diagonal(dim1=1, dim2=2).fill_(float('inf'))
    vals, nbr = dist.topk(min(k, N), dim=-1, largest=False)
    own = torch.arange(N, device=x.device).view(1, N, 1).expand_as(nbr)
    return torch.where(torch.isinf(vals), own, nbr)


class EdgeConv(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.a = nn.Linear(i, o)
        self.b = nn.Linear(i, o, bias=False)
        self.norm = nn.LayerNorm(o)

    def forward(self, h, nbr):
        B, N, k = nbr.shape
        bh = self.b(h)
        bj = bh.gather(1, nbr.reshape(B, N * k, 1).expand(-1, -1, bh.shape[-1])).view(B, N, k, -1)
        e = self.a(h).unsqueeze(2) + bj - bh.unsqueeze(2)
        return F.leaky_relu(self.norm(e), 0.1).max(2).values


class JetGNN(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        dims = [5, hidden, hidden, hidden]
        self.convs = nn.ModuleList(EdgeConv(dims[i], dims[i + 1]) for i in range(3))
        self.mix = nn.Sequential(nn.Linear(3 * hidden, 256), nn.LeakyReLU(0.1))
        self.head = nn.Sequential(nn.Linear(512, 128), nn.LeakyReLU(0.1), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, x, mask, nbr=None):
        if nbr is None:
            nbr = knn(x, mask, K)
        m, hs, h = mask.unsqueeze(-1), [], x
        for conv in self.convs:
            h = conv(h, nbr) * m
            hs.append(h)
        h = self.mix(torch.cat(hs, -1))
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        mx = h.masked_fill(~m, float('-inf')).max(1).values.masked_fill(~mask.any(1, keepdim=True), 0.0)
        return self.head(torch.cat([mean, mx], 1)).squeeze(1)
