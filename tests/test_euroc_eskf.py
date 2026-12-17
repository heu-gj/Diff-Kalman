import unittest
from pathlib import Path

import numpy as np
import torch

from datasets import build_system
from engine.metrics import quadratic, trajectory_errors
from models import DiffKalman, KalmanFilter, DiffKalmanLoss
from utils.config import load_config

from tests.reference_eskf import inject, predict_covariance, propagate, rotation, update


class ESKFTest(unittest.TestCase):
    def test_trajectory_metrics(self):
        truth = torch.tensor(self.x).repeat(21, 1)
        truth[:, 0] = torch.arange(21)
        estimate = truth.clone()
        estimate[:, 0] += 3
        for values in dict(trajectory_errors(estimate, truth, 10)).values():
            torch.testing.assert_close(values, torch.zeros_like(values))
        estimate[:, 0] += truth[:, 0]
        scores = dict(trajectory_errors(estimate, truth, 10))
        self.assertEqual(scores["rpe_m"].mean().item(), 10.)
        for distance in (3, 5, 10):
            self.assertEqual(scores[f"rte_{distance}m"].mean().item(), distance)
        P = torch.stack([torch.eye(3), torch.zeros(3, 3)])
        torch.testing.assert_close(quadratic(torch.ones(2, 3), P), torch.tensor([3.]))

    def test_batch_with_variable_imu_intervals(self):
        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/euroc.yaml")
        system = build_system(cfg)
        rng = np.random.default_rng(12)
        u = rng.normal(size=(2, 20, 6))
        dt = rng.uniform(.0049, .0051, size=(2, 20))
        initial = np.stack([inject(self.x, rng.normal(size=15)) for _ in range(2)])
        prior, A, Q = system.dynamics(torch.tensor(initial)[:, :, None], torch.tensor(u), torch.tensor(dt))
        noise = np.array(cfg["system"]["noise"]) * cfg["system"]["noise_scale"]
        for k in range(2):
            x, P, jac = initial[k], np.zeros((15, 15)), np.eye(15)
            for sample, h in zip(u[k], dt[k]):
                x, F = propagate(x, sample[:3], sample[3:], h)
                P = predict_covariance(P, F, h, noise)
                jac = F @ jac
            np.testing.assert_allclose(prior[k, :, 0], x, atol=1e-12)
            np.testing.assert_allclose(A[k], jac, atol=1e-12)
            np.testing.assert_allclose(Q[k], P, atol=1e-14)

    def test_increment_scale_per_track_and_checkpoint(self):
        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/euroc.yaml")
        model = DiffKalman(build_system(cfg), **cfg["model"])
        tracks = torch.tensor(self.x).repeat(2, 2, 1)
        tracks[0, 1, 0] = 3
        tracks[1, :, 0] = torch.tensor([1000., 1004.])
        with self.assertRaises(ValueError):
            model.init_state(initial_state=tracks[0])
        model.fit_increment_scale(tracks)
        self.assertAlmostEqual(model.increment_scale[0, 0, 0].item(), np.sqrt(12.5), places=6)
        self.assertTrue((model.increment_scale > 0).all())
        loaded = DiffKalman(build_system(cfg), **cfg["model"])
        loaded.load_state_dict(model.state_dict())
        torch.testing.assert_close(loaded.increment_scale, model.increment_scale)

    def test_torch_interval_and_gradients(self):
        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/euroc.yaml")
        system = build_system(cfg)
        model = DiffKalman(system, **cfg["model"]).eval()
        model.fit_increment_scale([torch.tensor(np.stack([self.x, inject(self.x, np.linspace(.01, .15, 15))]))])
        noise = np.array(cfg["system"]["noise"]) * cfg["system"]["noise_scale"]
        gyro, accel = np.array([.3, -.4, .1]), np.array([.1, -.2, 9.7])
        x, P = self.x.copy(), np.eye(15)*.01
        z = np.array([.3, .4, .1])
        for _ in range(20):
            x, F = propagate(x, gyro, accel, .005)
            P = predict_covariance(P, F, .005, noise)
        x, P = update(x, P, z, cfg["system"]["sigma"])
        for filt in (KalmanFilter(system), model):
            state = filt.init_state(initial_state=torch.tensor(self.x)[None])
            state.P = torch.eye(15, dtype=torch.double)[None]*.01
            out, _ = filt.step(torch.tensor(z)[None], state,
                               torch.tensor(np.r_[gyro, accel]).expand(1, 20, 6),
                               torch.full((1, 20), .005, dtype=torch.double))
            if filt.baseline:
                np.testing.assert_allclose(out.posterior.detach()[0], x, atol=1e-11)
                np.testing.assert_allclose(out.posterior_covariance.detach()[0], P, atol=1e-11)
                base = out
        history = system.features(state.history).float()
        scaled = history / model.increment_scale
        neural = model.state_trans(scaled, scaled[:, :, -1:]) * model.increment_scale
        self.assertGreater(neural.norm().item(), 0)
        physical = base.increment.float().unsqueeze(-1)
        alpha = out.alpha.unsqueeze(-1)
        delta = alpha * neural + (1 - alpha) * physical
        torch.testing.assert_close(out.increment, delta.squeeze(-1))
        torch.testing.assert_close(out.prior, system.inject(state.x, delta).squeeze(-1))
        model_prior, propagated, Q = model.propagate(
            state, torch.tensor(np.r_[gyro, accel]).expand(1, 20, 6),
            torch.full((1, 20), .005, dtype=torch.double))
        scale, _ = model.scale_p_gru(alpha * (neural - physical), state.hidden_p)
        torch.testing.assert_close(out.scale_p, scale.double())
        cov = out.scale_p @ propagated @ out.scale_p.mT + Q
        shift = system.difference(out.prior.unsqueeze(-1), model_prior)
        torch.testing.assert_close(out.prior_covariance, system.reset_covariance(cov, shift))
        torch.testing.assert_close(out.kalman_gain, out.scale_k @ out.analytic_gain)
        loss, _ = DiffKalmanLoss(system, **cfg["loss"])(out, torch.tensor(self.x)[None])
        loss.backward()
        for head in (model.state_trans.projection.lin2, model.alpha_gru.fc2,
                     model.scale_p_gru.fc2, model.scale_k_gru.fc2):
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertGreater(head.weight.grad.norm().item(), 0)

    def setUp(self):
        self.x = np.zeros(16)
        self.x[6] = 1

    def test_static_and_accelerating_with_bias(self):
        self.x[10:] = [0.1, 0.2, 0.3, 0.5, 0.5, 0.5]
        for a in (0, 2):
            x = self.x.copy()
            for _ in range(200):
                x = propagate(x, self.x[10:13], self.x[13:] + [a, 0, 9.81], .005, False)
            np.testing.assert_allclose(x[:6], [a/2, 0, 0, a, 0, 0], atol=1e-10)

    def test_rotation(self):
        x = self.x
        for _ in range(200):
            x = propagate(x, np.array([0, 0, np.pi/2]), np.array([0, 0, 9.81]), .005, False)
        np.testing.assert_allclose(rotation(x[6:10])[:, 0], [0, 1, 0], atol=1e-10)

    def test_transition_columns(self):
        x = inject(self.x, np.linspace(-.3, .4, 15))
        args = (np.array([1., 2., -3.]), np.array([4., -1., 9.]), .005)
        y, F = propagate(x, *args)
        for delta in np.eye(15) * 1e-6:
            actual = propagate(inject(x, delta), *args, linearize=False)
            np.testing.assert_allclose(actual, inject(y, F @ delta), rtol=0, atol=1e-12)

    def test_covariance_and_position_update(self):
        _, F = propagate(self.x, np.zeros(3), np.array([0, 0, 9.81]), .005)
        P = predict_covariance(np.eye(15), F, .005, [.001, .02, .0001, .003])
        x, cov = update(self.x, P, np.ones(3), .5)
        np.testing.assert_allclose(cov, cov.T)
        self.assertGreater(np.linalg.eigvalsh(cov).min(), 0)
        self.assertLess(np.trace(cov[:3, :3]), np.trace(P[:3, :3]))
        self.assertTrue(np.all((x[:3] > 0) & (x[:3] < 1)))
        self.assertAlmostEqual(np.linalg.norm(x[6:10]), 1)
