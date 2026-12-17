"""Common state-space interface with Euclidean defaults."""
import torch
from torch import nn


class System(nn.Module):
    inertial = False
    baseline_name = "KF/EKF"
    fusion = False
    normalize_gsp = False
    jitter = 1e-8

    def register_matrices(self):
        # Keep system matrices out of legacy neural-network state_dict files.
        for name in ("F", "H", "Q", "R", "P", "C"):
            if hasattr(self, name):
                value = getattr(self, name)
                delattr(self, name)
                self.register_buffer(name, value, persistent=False)

    def initial(self, observation, baseline):
        x = observation.new_zeros(observation.size(0), self.m, 1)
        x[:, :self.n] = observation.reshape(-1, self.n, 1)
        return x

    def initial_state(self, value):
        return value.reshape(value.size(0), self.m, 1)

    def dynamics(self, x, control, dt):
        prior, F = self.transition(x, control, dt)
        return prior, F, self.Q

    def difference(self, y, x):
        return self.canonical(y - x)

    def inject(self, x, dx):
        return self.canonical(x + dx)

    def reset_covariance(self, cov, dx):
        return cov

    def prior_covariance(self, cov, model_prior, fused_prior):
        return 0.5 * (cov + cov.mT) if self.fusion else cov

    def observation(self, x):
        H = self.H.expand(x.size(0), -1, -1)
        return torch.bmm(H, x), H

    def interval(self, dt):
        if dt is None:
            return self.dt
        return torch.as_tensor(dt, device=self.H.device, dtype=self.H.dtype).reshape(-1, 1, 1)

    def canonical(self, x):
        return x

    def features(self, history):
        return history
