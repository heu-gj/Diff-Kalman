import unittest

import torch

from datasets.lorenz import LorenzSystem
from datasets.mot17 import MOT17System
from datasets.nclt import NCLTSystem
from models import DiffKalman, KalmanFilter, DiffKalmanLoss


class FilterTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(10)
        torch.set_num_threads(1)

    def test_alpha_init_bias(self):
        default = DiffKalman(LorenzSystem())
        torch.manual_seed(10)
        model = DiffKalman(LorenzSystem(), alpha_init_bias=-6.0)
        for key, value in default.state_dict().items():
            expected = torch.full_like(value, -6.0) if key == "alpha_gru.fc2.bias" else value
            torch.testing.assert_close(model.state_dict()[key], expected)
        model.load_state_dict(default.state_dict())
        torch.testing.assert_close(model.alpha_gru.fc2.bias, default.alpha_gru.fc2.bias)
        self.assertTrue(model.alpha_gru.fc2.bias.requires_grad)

    def test_online_matches_forward(self):
        for system in (MOT17System(), LorenzSystem()):
            obs = torch.randn(2, 6, system.n)
            for model in (KalmanFilter(system), DiffKalman(system, history_length=1),
                          DiffKalman(system, history_length=3)):
                model.eval()
                outputs = model(obs)
                state = model.init_state(obs[:, 0])
                for t, y in enumerate(obs.unbind(dim=1)):
                    step, state = model.step(y, state)
                    for k in ("prior", "posterior", "kalman_gain", "posterior_covariance"):
                        torch.testing.assert_close(getattr(outputs, k)[:, t], getattr(step, k))
                    self.assertFalse(state.x.requires_grad)
                    self.assertFalse(state.P.requires_grad)

    def test_covariance_and_gain(self):
        system = MOT17System()
        model = DiffKalman(system).double().eval()
        y = torch.randn(3, 4, dtype=torch.float64)
        state = model.init_state(y)
        out, _ = model.step(y, state)
        P = system.F @ state.P @ system.F.T
        torch.testing.assert_close(out.prior_covariance, out.scale_p @ P @ out.scale_p.mT + system.Q)
        K = out.scale_k @ out.analytic_gain
        torch.testing.assert_close(out.kalman_gain, K)
        A = torch.eye(8) - K @ system.H
        expected = A @ out.prior_covariance @ A.mT + K @ system.R @ K.mT
        torch.testing.assert_close(out.posterior_covariance, expected + torch.eye(8) * 1e-8)
        self.assertGreaterEqual(torch.linalg.eigvalsh(out.posterior_covariance).min().item(), 0)

    def test_lorenz_local_map(self):
        system = LorenzSystem(taylor_order=1, dt=0.02)
        x = torch.tensor([[[1.], [2.], [3.]]])
        prior, F = system.transition(x)
        expected = torch.tensor([[-10., 10., 0.], [25., -1., 0.], [2., 0., -8/3]])
        torch.testing.assert_close(F[0], torch.eye(3) + expected * .02)
        torch.testing.assert_close(prior, F @ x)

    def test_sparse_gps(self):
        system = NCLTSystem()
        model = DiffKalman(system, history_length=4).eval()
        state = model.init_state(initial_state=torch.zeros(2, 6))
        wheel = torch.tensor([[1., 3., 0., 0.], [2., 4., 3.5, 0.]])
        pred, J = system.transition(state.x, wheel)
        self.assertEqual(pred[0, 0].item(), 2)
        self.assertLess(pred[1, 4].item(), 0)
        self.assertEqual(J[0].sum().item(), 2)
        gps = torch.tensor([[float("nan"), 0.], [1., 2.]])
        out, nxt = model.step(gps, state, control=wheel)
        self.assertTrue(out.posterior.isfinite().all())
        torch.testing.assert_close(out.posterior[0], out.prior[0])
        torch.testing.assert_close(out.posterior_covariance[0], out.prior_covariance[0])
        torch.testing.assert_close(state.hidden_k[:, 0], nxt.hidden_k[:, 0])
        self.assertEqual(out.kalman_gain[0].abs().max().item(), 0)
        self.assertGreater(out.kalman_gain[1].abs().max().item(), 0)

    def test_full_state_covariance_and_gradients(self):
        system = MOT17System()
        model = DiffKalman(system, history_length=3)
        y = torch.randn(2, 4)
        out, _ = model.step(y, model.init_state(y))
        criterion = DiffKalmanLoss(system)
        target = torch.randn(2, 8)
        loss, parts = criterion(out, target)
        modified = target.clone()
        modified[:, 4:] += 20
        _, changed = criterion(out, modified)
        self.assertEqual(parts["prior"], changed["prior"])
        self.assertNotEqual(parts["covariance"], changed["covariance"])
        loss.backward()
        for head in (model.alpha_gru, model.scale_p_gru, model.scale_k_gru):
            self.assertTrue(torch.isfinite(head.fc2.weight.grad).all())
        self.assertIsNone(model.scale_p_gru.preprocess2.weight.grad)
