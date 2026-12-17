"""Optional local cross-check: python -m tests.compare_legacy ../Diff-Kalman-Re"""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from datasets import build_system
from datasets.loader import build_loader
from models import DiffKalman, DiffKalmanLoss


def compare(root, name, source, original):
    cfg = yaml.safe_load(Path(f"configs/{name}.yaml").read_text())
    spec = importlib.util.spec_from_file_location("original_system", root / source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    m = cfg["model"]
    old_cfg = SimpleNamespace(batch=2, T=10, cuda_id=0, seq_len=m["history_length"],
                              embedding_dim=m["embedding_dim"], hidden_dim=m["hidden_dim"],
                              layers_num=1, num_layers=1, dropout=m["dropout"], num_heads=1,
                              downsample_rate=1, alpha=m["scaling_bound"])
    batch = next(iter(build_loader(cfg, "val", smoke=True)))
    obs = batch["observations"][:, :10]
    torch.manual_seed(10)
    legacy = original(old_cfg, module.parameters).cpu().eval()
    legacy.device = torch.device("cpu")
    legacy.init_parameters()
    legacy.init_sequences(obs[:, 0, :, None])
    torch.manual_seed(10)
    model = DiffKalman(build_system(cfg), **m).eval()
    torch.testing.assert_close(model.state_dict(), legacy.state_dict(), rtol=0, atol=0)
    model.load_state_dict(legacy.state_dict(), strict=True)
    loss = DiffKalmanLoss(model.system)
    state = model.init_state(obs[:, 0])
    seen = {}

    def capture(key):
        def hook(module, inputs, result):
            seen[key] = result[0]
        return hook

    legacy.alpha_gru.register_forward_hook(capture("alpha"))
    legacy.scale_p_gru.register_forward_hook(capture("scale_p"))
    legacy.scale_k_gru.register_forward_hook(capture("scale_k"))
    max_error = 0.0
    for t, y in enumerate(obs.unbind(1)):
        target = batch["targets"][:, t]
        ref = legacy(y)
        out, state = model.step(y, state)
        old_loss = legacy.loss(ref, target)[0]
        new_loss = loss(out, target)[0]
        for a, b in [(out.prior, ref[0].squeeze(-1)), (out.posterior, ref[1].squeeze(-1)),
                     (out.prior_covariance, ref[2][2]), (out.posterior_covariance, legacy.m2x_posterior),
                     (out.alpha, seen["alpha"].squeeze(-1)), (out.scale_p, seen["scale_p"]),
                     (out.scale_k, seen["scale_k"]), (new_loss, old_loss)]:
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
            max_error = max(max_error, (a-b).detach().abs().max().item())
        old_loss.backward()
        new_loss.backward()
        for key, p in model.named_parameters():
            torch.testing.assert_close(p.grad, legacy.get_parameter(key).grad, rtol=1e-5, atol=1e-6)
        legacy.zero_grad()
        model.zero_grad()
    print(name, "10 steps: initialization, outputs, losses and gradients OK. Max output error:", max_error)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(root))
    from nn.diffkalman_kf import DiffKalmanV3_1 as Linear
    from nn.diffkalman_ekf import DiffKalmanV3_1 as Nonlinear

    compare(root, "mot17", "dataset/MOT17/parameters/parameters.py", Linear)
    compare(root, "lorenz", "dataset/LorenzAtractor/parameters/parameters.py", Nonlinear)
