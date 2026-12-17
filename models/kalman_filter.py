"""Shared KF/EKF recursion. External vectors are [B,D], internal states [B,D,1]."""
from dataclasses import dataclass, fields
from typing import Optional

import torch
from torch import Tensor, nn


@dataclass
class FilterState:
    x: Tensor
    P: Tensor
    history: Optional[Tensor] = None
    hidden_alpha: Optional[Tensor] = None
    hidden_p: Optional[Tensor] = None
    hidden_k: Optional[Tensor] = None


@dataclass
class Prediction:
    x: Tensor
    P: Tensor
    alpha: Optional[Tensor] = None
    scale_p: Optional[Tensor] = None
    hidden_alpha: Optional[Tensor] = None
    hidden_p: Optional[Tensor] = None
    increment: Optional[Tensor] = None


@dataclass
class FilterOutput:
    prior: Tensor
    posterior: Tensor
    prior_covariance: Tensor
    posterior_covariance: Tensor
    innovation: Tensor
    analytic_gain: Tensor
    kalman_gain: Tensor
    alpha: Optional[Tensor] = None
    scale_p: Optional[Tensor] = None
    scale_k: Optional[Tensor] = None
    previous: Optional[Tensor] = None
    increment: Optional[Tensor] = None


class KalmanFilter(nn.Module):
    baseline = True

    def __init__(self, system):
        super().__init__()
        self.system = system
        self.m, self.n = system.m, system.n

    def init_state(self, observation=None, *, initial_state=None):
        if initial_state is not None:
            x = self.system.initial_state(initial_state)
        else:
            x = self.system.initial(observation, self.baseline)
        return FilterState(x, self.system.P.expand(x.size(0), -1, -1).clone())

    def propagate(self, state, control, dt):
        x, F, Q = self.system.dynamics(state.x, control, dt)
        # Process noise is added once, after the optional learned scaling.
        return x, F @ state.P @ F.mT, Q

    def predict(self, state, control=None, dt=None):
        x, propagated, Q = self.propagate(state, control, dt)
        return Prediction(x, propagated + Q, increment=self.system.difference(x, state.x).squeeze(-1))

    @staticmethod
    def compute_gain(P, H, R):
        S = H @ P @ H.mT + R
        return torch.linalg.solve(S.mT, (P @ H.mT).mT).mT

    @staticmethod
    def joseph_update(P, K, H, R, eps=1e-8):
        eye = torch.eye(P.size(-1), dtype=P.dtype, device=P.device)
        A = eye - K @ H
        post = A @ P @ A.mT + K @ R @ K.mT
        return 0.5 * (post + post.mT) + eps * eye

    def correct_gain(self, prediction, state, innovation, gain, valid):
        return gain, None, None

    def update(self, observation, prediction, state, mask=None):
        y = observation.reshape(state.x.size(0), self.n, 1)
        expected, H = self.system.observation(prediction.x)
        R = self.system.R.expand(y.size(0), -1, -1)
        valid = torch.isfinite(y).all(dim=(1, 2))
        if mask is not None:
            valid = valid & mask.reshape(-1).bool()
        use = valid[:, None, None]
        innovation = torch.where(use, y - expected, 0.0)
        analytic = self.compute_gain(prediction.P, H, R)
        K, scale_k, hidden_k = self.correct_gain(prediction, state, innovation, analytic, valid)
        K = torch.where(use, K, 0.0)
        P = self.joseph_update(prediction.P, K, H, R, self.system.jitter)
        dx = K @ innovation
        x = self.system.inject(prediction.x, dx)
        P = self.system.reset_covariance(P, dx)
        P = torch.where(use, P, prediction.P)

        output = FilterOutput(
            prediction.x.squeeze(-1), x.squeeze(-1), prediction.P, P,
            innovation.squeeze(-1), analytic, K, prediction.alpha, prediction.scale_p, scale_k,
            previous=state.x.squeeze(-1), increment=prediction.increment,
        )
        # V3_1 backpropagates through this step only, not through earlier observations.
        next_state = FilterState(x.detach(), P.detach())
        if state.history is not None:
            next_state.history = torch.cat([state.history[:, :, 1:], next_state.x], dim=2)
            next_state.hidden_alpha = prediction.hidden_alpha.detach()
            next_state.hidden_p = prediction.hidden_p.detach()
            next_state.hidden_k = hidden_k.detach()
        return output, next_state

    def step(self, observation, state, control=None, dt=None, mask=None):
        prediction = self.predict(state, control, dt)
        return self.update(observation, prediction, state, mask)

    def iterate(self, observations, controls=None, initial_state=None, mask=None, dt=None):
        """Stream outputs without retaining an entire sequence in memory."""
        if observations.ndim != 3 or observations.size(2) != self.n or not observations.size(1):
            raise ValueError(f"Expected non-empty observations [B,T,{self.n}]")
        state = self.init_state(observations[:, 0], initial_state=initial_state)
        # Legacy Pipeline initializes from y[0] and runs t=0,...,T-1.
        for t in range(observations.size(1)):
            output, state = self.step(
                observations[:, t], state,
                control=None if controls is None else controls[:, t],
                dt=dt[:, t] if torch.is_tensor(dt) and dt.ndim >= 2 else dt,
                mask=None if mask is None else mask[:, t],
            )
            yield output

    def forward(self, observations, controls=None, initial_state=None, mask=None, dt=None):
        outputs = list(self.iterate(observations, controls, initial_state, mask, dt))
        return FilterOutput(**{
            f.name: torch.stack([getattr(out, f.name) for out in outputs], dim=1)
            for f in fields(FilterOutput) if getattr(outputs[0], f.name) is not None
        })
