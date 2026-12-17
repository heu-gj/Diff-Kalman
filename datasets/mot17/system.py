import torch

from ..system import System


class MOT17System(System):
    """Original [x,y,w,h,vx,vy,vw,vh] constant-velocity system."""
    m, n = 8, 4

    def __init__(self, dt=1.0, q_var=0.01, r_var=0.01):
        super().__init__()
        self.dt = dt
        self.F = torch.eye(self.m)
        self.F[:4, 4:] = torch.eye(4) * dt
        self.H = torch.eye(self.n, self.m)
        self.P = torch.eye(self.m)
        self.Q = torch.eye(self.m) * q_var
        self.R = torch.eye(self.n) * r_var
        self.register_matrices()

    def initial(self, observation, baseline):
        x = super().initial(observation, baseline)
        if baseline:
            x[:, 4:] = 1e-2
        return x

    def transition(self, x, control=None, dt=None):
        F = self.F.expand(x.size(0), -1, -1)
        if dt is not None:
            F = F.clone()
            F[:, :4, 4:] = self.H[:, :4] * self.interval(dt)
        return torch.bmm(F, x), F
