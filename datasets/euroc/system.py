import torch
from torch.nn import functional as F

from datasets.system import System
from utils.inertial import difference, exp_q, inject, jr, multiply, rotation, skew


class EuRoCSystem(System):
    baseline_name = "ESKF"
    m, n = 15, 3
    fusion = True
    jitter = 0.
    inertial = True

    def __init__(self, sigma, noise_scale, noise):
        super().__init__()
        if sigma <= 0 or noise_scale <= 0:
            raise ValueError("Invalid EuRoC noise")
        eye = torch.eye(15, dtype=torch.float64)
        std = torch.tensor(noise, dtype=torch.float64).repeat_interleave(3) * noise_scale
        self.register_buffer("eye", eye)
        self.register_buffer("gravity", torch.tensor([0., 0., -9.81], dtype=torch.float64))
        self.register_buffer("white", std[:6])
        self.register_buffer("walk", torch.diag(torch.cat((std.new_zeros(9), std[6:]**2))))
        self.register_buffer("P", torch.zeros_like(eye))
        self.register_buffer("R", sigma**2 * eye[:3, :3])

    def initial(self, observation, baseline):
        raise ValueError("EuRoC requires a 16D initial state")

    def initial_state(self, value):
        x = value.double().reshape(-1, 16)
        return torch.cat((x[:, :6], F.normalize(x[:, 6:10]), x[:, 10:]), -1).unsqueeze(-1)

    def features(self, history):
        # Express each pose relative to the oldest state, not as raw quaternions.
        flat = history.transpose(1, 2).reshape(-1, 16)
        anchor = history[:, :, :1].expand_as(history).transpose(1, 2).reshape(-1, 16)
        return difference(flat, anchor).reshape(len(history), -1, 15).transpose(1, 2)

    def difference(self, y, x):
        return difference(y.squeeze(-1), x.squeeze(-1)).unsqueeze(-1)

    def inject(self, x, dx):
        return inject(x.squeeze(-1), dx.squeeze(-1).double()).unsqueeze(-1)

    def reset_covariance(self, cov, dx):
        reset = self.eye.expand_as(cov).clone()
        reset[:, 6:9, 6:9] = jr(dx[:, 6:9, 0].double())
        P = reset @ cov @ reset.mT
        return (P + P.mT) / 2

    def dynamics(self, x, control, dt):
        x = x.squeeze(-1)
        # Biases are constant until the next position fix. Compute all midpoint
        # rotations and Jacobians as a batch, retaining the ordered recurrence.
        batch, steps = dt.shape
        h = dt.double().reshape(-1, 1)
        u = (control.double() - x[:, None, 10:]).reshape(-1, 6)
        phi, force = u[:, :3] * h, u[:, 3:]
        q = x[:, 6:10]
        starts = []
        for dq in exp_q(phi).reshape(batch, steps, 4).unbind(1):
            starts.append(q)
            q = multiply(q, dq)
        mid = rotation(multiply(torch.stack(starts, 1).reshape(-1, 4), exp_q(phi/2)))
        a = (mid @ force.unsqueeze(-1)).squeeze(-1) + self.gravity
        dv = (h*a).reshape(batch, steps, 3)
        v = x[:, None, 3:6] + dv.cumsum(1)
        p = x[:, :3] + ((v - 0.5*dv) * h.view(batch, steps, 1)).sum(1)
        prior = torch.cat((p, v[:, -1], q, x[:, 10:]), -1)

        h = h.unsqueeze(-1)
        inv = rotation(exp_q(-phi/2))
        da = -mid @ skew(force)
        T = self.eye.expand(batch * steps, -1, -1).clone()
        T[:, 3:6, 6:9] = h * da @ inv
        T[:, 3:6, 9:12] = -0.5*h*h * da @ jr(phi/2)
        T[:, 3:6, 12:] = -h * mid
        T[:, :3, 3:6] = h * self.eye[:3, :3]
        T[:, :3, 6:] = 0.5*h*T[:, 3:6, 6:]
        T[:, 6:9, 6:9] = inv @ inv
        T[:, 6:9, 9:12] = -h * jr(phi)
        G = T[:, :, 9:] * self.white
        G[:, 9:] = 0
        noise = (G @ G.mT) / h + h*self.walk
        A = self.eye.expand(batch, -1, -1)
        Q = torch.zeros_like(A)
        for Fk, Qk in zip(T.view(batch, steps, 15, 15).unbind(1),
                          noise.view(batch, steps, 15, 15).unbind(1)):
            A = Fk @ A
            Q = Fk @ Q @ Fk.mT + Qk
        return prior.unsqueeze(-1), A, Q

    def observation(self, x):
        return x[:, :3], self.eye[:3].expand(x.size(0), -1, -1)

    def prior_covariance(self, cov, model_prior, fused_prior):
        # Recenter using the actual relative rotation, not a difference of rotation vectors.
        return self.reset_covariance(cov, self.difference(fused_prior, model_prior))
