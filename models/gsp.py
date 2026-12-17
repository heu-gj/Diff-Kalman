"""Original V3_1 GRU heads, with unchanged parameter names and order."""
import torch
from torch import nn


class GSPAlpha(nn.Module):
    def __init__(self, cfg, system):
        super().__init__()
        self.preprocess1 = nn.Linear(system.m, cfg.embedding_dim)
        self.preprocess2 = nn.Linear(system.m, cfg.embedding_dim)
        self.gru = nn.GRU(cfg.embedding_dim, cfg.hidden_dim, cfg.num_layers, batch_first=True)
        self.fc2 = nn.Linear(cfg.hidden_dim, system.m)

    def forward(self, model_delta, neural_delta, hidden):
        x = self.preprocess1(model_delta.squeeze(-1)) + self.preprocess2(neural_delta.squeeze(-1))
        out, hidden = self.gru(x.unsqueeze(1), hidden)
        return self.fc2(out[:, -1]).sigmoid().unsqueeze(-1), hidden


class GSPP(nn.Module):
    def __init__(self, cfg, system):
        super().__init__()
        self.bound = cfg.alpha
        self.preprocess1 = nn.Linear(system.m, cfg.embedding_dim)
        # Retain the unused V3_1 projection for strict checkpoint and RNG compatibility.
        self.preprocess2 = nn.Linear(system.m ** 2, cfg.embedding_dim)
        self.gru = nn.GRU(cfg.embedding_dim, cfg.hidden_dim, cfg.num_layers, batch_first=True)
        self.fc2 = nn.Linear(cfg.hidden_dim, system.m)

    def forward(self, discrepancy, hidden):
        x = self.preprocess1(discrepancy.transpose(1, 2))
        out, hidden = self.gru(x, hidden)
        return torch.diag_embed(self.bound * self.fc2(out.squeeze(1)).sigmoid()), hidden


class GSPK(nn.Module):
    def __init__(self, cfg, system):
        super().__init__()
        self.bound = cfg.alpha
        self.preprocess1 = nn.Linear(system.n, cfg.embedding_dim)
        self.preprocess2 = nn.Linear(system.m, cfg.embedding_dim)
        self.gru = nn.GRU(cfg.embedding_dim, cfg.hidden_dim, cfg.num_layers, batch_first=True)
        self.fc2 = nn.Linear(cfg.hidden_dim, system.m)

    def forward(self, innovation, p_diagonal, hidden):
        y = self.preprocess1(innovation.transpose(1, 2))
        p = self.preprocess2(p_diagonal.transpose(1, 2))
        out, hidden = self.gru(p + y, hidden)
        return torch.diag_embed(self.bound * self.fc2(out.squeeze(1)).sigmoid()), hidden
