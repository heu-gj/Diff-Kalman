import math

import torch

from ..system import System


class LorenzSystem(System):
    """LorenzAtractor/parameters.py: the original local Taylor transition."""
    m = n = 3
    normalize_gsp = True

    def __init__(self, sigma=10.0, rho=28.0, beta=8/3, dt=0.02,
                 taylor_order=5, q_var=0.15000130236148834, r_var=1.0, baseline_ones=True):
        super().__init__()
        self.dt = dt
        self.order = taylor_order
        self.baseline_ones = baseline_ones
        self.C = torch.tensor([[-sigma, sigma, 0], [rho, -1, 0], [0, 0, -beta]],
                              dtype=torch.float32)
        self.P = torch.zeros(3, 3)
        self.Q = torch.eye(3) * q_var
        self.R = torch.eye(3) * r_var
        self.H = torch.eye(3)
        self.register_matrices()

    def initial(self, observation, baseline):
        if baseline and self.baseline_ones:
            return observation.new_ones(observation.size(0), 3, 1)
        return super().initial(observation, baseline)

    def transition(self, x, control=None, dt=None):
        B = x.new_zeros(x.size(0), 3, 3)
        B[:, 1, 0] = -x[:, 2, 0]
        B[:, 2, 0] = x[:, 1, 0]
        A = (B + self.C) * self.interval(dt)
        F = torch.eye(3, device=x.device, dtype=x.dtype).expand_as(A)
        for j in range(1, self.order + 1):
            F = F + torch.matrix_power(A, j) / math.factorial(j)
        return torch.bmm(F, x), F
