from typing import Sequence, Tuple

import torch

from ..system import System


def wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    return torch.remainder(angle + torch.pi, 2 * torch.pi) - torch.pi


class NCLTSystem(System):
    """Six-state wheel/GPS model used by the FilterNet NCLT benchmark."""

    fusion = True
    jitter = 0.0
    m = 6
    n = 2

    def __init__(
        self,
        dt: float = 1.0,
        q_diag: Sequence[float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        r_diag: Sequence[float] = (1.0, 1.0),
        p_diag: Sequence[float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    ) -> None:
        super().__init__()
        if len(q_diag) != self.m or len(p_diag) != self.m:
            raise ValueError("q_diag and p_diag must contain six values")
        if len(r_diag) != self.n:
            raise ValueError("r_diag must contain two values")

        self.dt = float(dt)
        self.F = torch.eye(self.m, dtype=torch.float32)
        self.H = torch.zeros(self.n, self.m, dtype=torch.float32)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.Q = torch.diag(torch.as_tensor(q_diag, dtype=torch.float32))
        self.R = torch.diag(torch.as_tensor(r_diag, dtype=torch.float32))
        self.P = torch.diag(torch.as_tensor(p_diag, dtype=torch.float32))
        self.register_matrices()

    def initial(self, observation, baseline):
        raise ValueError("NCLT requires initial_state from the sequence")

    def canonical(self, x):
        return torch.cat([x[:, :4], wrap_to_pi(x[:, 4:5]), x[:, 5:]], dim=1)

    def features(self, history):
        return torch.cat([history[:, :2] - history[:, :2, -1:], history[:, 2:]], dim=1)

    def transition(self, state: torch.Tensor, control=None, dt=None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply the wheel/heading transition and return its state Jacobian."""
        if control is None:
            raise ValueError("NCLT requires [left, right, heading, omega] controls")
        wheel = control.reshape(state.size(0), 4, 1)
        dt = self.interval(dt)
        if state.ndim != 3 or wheel.ndim != 3:
            raise ValueError("state and wheel must have shape [batch, dim, 1]")

        left = wheel[:, 0:1]
        right = wheel[:, 1:2]
        heading = wheel[:, 2:3]
        omega = wheel[:, 3:4]
        speed = 0.5 * (left + right)
        vx = speed * torch.cos(heading)
        vy = speed * torch.sin(heading)

        prior = torch.cat(
            [
                state[:, 0:1] + dt * vx,
                state[:, 1:2] + dt * vy,
                vx,
                vy,
                wrap_to_pi(heading),
                omega,
            ],
            dim=1,
        )

        batch = state.shape[0]
        jacobian = torch.zeros(
            batch, self.m, self.m, dtype=state.dtype, device=state.device
        )
        jacobian[:, 0, 0] = 1.0
        jacobian[:, 1, 1] = 1.0
        return prior, jacobian
