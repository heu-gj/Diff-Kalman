import torch
from torch import nn
from torch.nn import functional as F


class DiffKalmanLoss(nn.Module):
    def __init__(self, system, prior=1.0, posterior=1.0, covariance=1.0, latent=0.0):
        super().__init__()
        self.n = system.n
        self.cov_dim = system.n if system.fusion else system.m
        self.fusion = system.fusion
        self.inertial = getattr(system, "inertial", False)
        self.weights = dict(prior=prior, posterior=posterior, covariance=covariance, latent=latent)

    @staticmethod
    def normalize(matrix):
        return matrix / (torch.norm(matrix, dim=(-2, -1), keepdim=True) + 1e-6)

    def forward(self, output, target):
        n, d = self.n, self.cov_dim
        # Preserve the original gradient through the sample-wise pseudo-label.
        error = (output.prior[..., :d] - target[..., :d]).unsqueeze(-1)
        pseudo = self.normalize(error @ error.mT)
        predicted = self.normalize(output.prior_covariance[..., :d, :d])
        parts = {
            "prior": F.mse_loss(output.prior[..., :n], target[..., :n]),
            "posterior": F.mse_loss(output.posterior[..., :n], target[..., :n]),
            "covariance": F.mse_loss(predicted, pseudo),
        }
        if self.inertial:
            from utils.inertial import difference
            for key in ("prior", "posterior"):
                parts[key] = parts[key] * n  # squared Euclidean position distance
            residual = difference(output.prior, target)
            parts["latent"] = residual[:, 3:].square().mean()
        elif self.fusion:
            residual = output.prior - target
            heading = (residual[..., 4] + torch.pi) % (2 * torch.pi) - torch.pi
            parts["latent"] = (residual[..., 2:4].square().mean() + heading.square().mean()
                               + residual[..., 5].square().mean()) / 3
        total = sum(self.weights[k] * v for k, v in parts.items())
        return total, {k: v.detach() for k, v in dict(parts, total=total).items()}
