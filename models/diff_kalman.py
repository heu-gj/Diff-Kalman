"""Difference-driven V3_1, preserving the original neural state_dict layout."""
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from .gsp import GSPAlpha, GSPP, GSPK
from .kalman_filter import KalmanFilter, Prediction
from .transformer import StateIncrementTransformer


class DiffKalman(KalmanFilter):
    baseline = False

    def __init__(self, system, history_length=32, embedding_dim=64, hidden_dim=64,
                 num_heads=1, transformer_layers=1, gru_layers=1, dropout=0.2,
                 scaling_bound=1.5, downsample_rate=1, normalize_increment=False,
                 alpha_init_bias=None):
        super().__init__(system)
        scale = torch.full((1, system.m, 1), torch.nan) if normalize_increment else None
        self.register_buffer("increment_scale", scale)
        self.history_length = history_length
        self.hidden_shape = (gru_layers, hidden_dim)
        cfg = SimpleNamespace(
            seq_len=history_length, embedding_dim=embedding_dim, hidden_dim=hidden_dim,
            num_heads=num_heads, layers_num=transformer_layers, num_layers=gru_layers,
            dropout=dropout, alpha=scaling_bound, downsample_rate=downsample_rate,
        )
        self.state_trans = StateIncrementTransformer(cfg, system)
        self.alpha_gru = GSPAlpha(cfg, system)
        if alpha_init_bias is not None:
            torch.nn.init.constant_(self.alpha_gru.fc2.bias, alpha_init_bias)
        self.scale_p_gru = GSPP(cfg, system)
        self.scale_k_gru = GSPK(cfg, system)

    @torch.no_grad()
    def fit_increment_scale(self, sequences):
        """Fit zero-preserving RMS scales from full, unwindowed training tracks."""
        if self.increment_scale is None:
            raise ValueError("Enable normalize_increment before fitting")
        squares = self.increment_scale.new_zeros(self.m, dtype=torch.float64)
        count = 0
        for states in sequences:
            x = states.to(squares.device).unsqueeze(-1)
            dx = self.system.difference(x[1:], x[:-1]).squeeze(-1)
            squares += dx.double().square().sum(0)
            count += len(dx)
        if not count or not torch.isfinite(squares).all():
            raise ValueError("No valid training increments")
        rms = (squares / count).sqrt().clamp_min(1e-8)
        self.increment_scale.copy_(rms.view(1, -1, 1))

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        from datasets import build_system

        ckpt = torch.load(path, weights_only=True, map_location="cpu")
        cfg = ckpt["config"]
        model = cls(build_system(cfg), **cfg["model"])
        model.load_state_dict(ckpt["state_dict"])
        return model.to(device).eval()

    def init_state(self, observation=None, *, initial_state=None):
        if self.increment_scale is not None and not torch.isfinite(self.increment_scale).all():
            raise ValueError("Fit increment scales on training states or load a fitted checkpoint")
        state = super().init_state(observation, initial_state=initial_state)
        state.history = state.x.expand(-1, -1, self.history_length).clone()
        layers, hidden = self.hidden_shape
        shape = (layers, state.x.size(0), hidden)
        param = next(self.parameters())
        state.hidden_alpha = param.new_zeros(shape)
        state.hidden_p = param.new_zeros(shape)
        state.hidden_k = param.new_zeros(shape)
        return state

    def predict(self, state, control=None, dt=None):
        system = self.system
        model_prior, propagated, Q = self.propagate(state, control, dt)
        dtype = state.hidden_alpha.dtype
        model_delta = system.difference(model_prior, state.x).to(dtype)
        history = system.features(state.history).to(dtype)
        if self.history_length == 1:
            query = history
        else:
            query = system.difference(state.history[:, :, -1:], state.history[:, :, -2:-1]).to(dtype)
        scale = self.increment_scale
        if scale is not None:
            history, query = history / scale, query / scale
        neural_delta = self.state_trans(history, query)
        if scale is not None:
            neural_delta = neural_delta * scale
        alpha, hidden_alpha = self.alpha_gru(model_delta, neural_delta, state.hidden_alpha)
        delta = alpha * neural_delta + (1 - alpha) * model_delta
        x = system.inject(state.x, delta)
        residual = alpha * (neural_delta - model_delta)

        features = F.normalize(residual, dim=1) if system.normalize_gsp else residual
        scale_p, hidden_p = self.scale_p_gru(features, state.hidden_p)
        scale_p = scale_p.to(propagated.dtype)
        P = scale_p @ propagated.detach() @ scale_p.mT + Q
        P = system.prior_covariance(P, model_prior, x)
        return Prediction(x, P, alpha.squeeze(-1), scale_p, hidden_alpha, hidden_p,
                          increment=delta.squeeze(-1))

    def correct_gain(self, prediction, state, innovation, gain, valid):
        p = prediction.scale_p.diagonal(dim1=1, dim2=2).unsqueeze(-1)
        if self.system.normalize_gsp:
            p = F.normalize(p, dim=1)
            innovation = F.normalize(innovation, dim=1)
        dtype = state.hidden_k.dtype
        scale_k, hidden = self.scale_k_gru(innovation.to(dtype), p.to(dtype), state.hidden_k)
        scale_k = scale_k.to(gain.dtype)
        hidden = torch.where(valid[None, :, None], hidden, state.hidden_k)
        return scale_k @ gain, scale_k, hidden
