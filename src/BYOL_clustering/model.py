import torch
from torch import nn
import torch.nn.functional as F
import copy

class MLPProjectionHead(nn.Module):
    def __init__(self, in_dim=512, hidden_dim=1024, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        return self.net(x)

class BYOL(nn.Module):
    def __init__(self, base_encoder):
        super().__init__()
        self.online_encoder = base_encoder
        self.online_proj = MLPProjectionHead(512)
        self.online_pred = MLPProjectionHead(256, 1024, 256)

        # target network (EMA copy)
        self.target_encoder = copy.deepcopy(base_encoder)
        self.target_proj = MLPProjectionHead(512)
        self._update_target(1.0)  # init as identical

    @torch.no_grad()
    def _update_target(self, tau=0.99):
        for online, target in zip(
            list(self.online_encoder.parameters()) + list(self.online_proj.parameters()),
            list(self.target_encoder.parameters()) + list(self.target_proj.parameters())
        ):
            target.data = tau * target.data + (1 - tau) * online.data

    def forward(self, x1, x2):
        # Online network
        o1 = self.online_proj(self.online_encoder(x1))
        p1 = self.online_pred(o1)

        o2 = self.online_proj(self.online_encoder(x2))
        p2 = self.online_pred(o2)

        # Target network
        with torch.no_grad():
            t1 = self.target_proj(self.target_encoder(x1))
            t2 = self.target_proj(self.target_encoder(x2))

        return p1, t2.detach(), p2, t1.detach()

def byol_loss(p, z):
    p = F.normalize(p, dim=-1)
    z = F.normalize(z, dim=-1)
    return 2 - 2 * (p * z).sum(dim=-1).mean()
