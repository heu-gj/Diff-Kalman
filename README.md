<h1 align="center">Diff-Kalman</h1>

<h3 align="center">
Difference-Driven Learning for Structure-Preserving Kalman Filtering
</h3>

<p align="center">
  <strong>NeurIPS 2026 Main Track · Poster</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/NeurIPS-2026-6B4EFF?style=flat-square" alt="NeurIPS 2026">
</p>

<p align="center">
  <a href="https://github.com/heu-gj/Diff-Kalman"><b>Repository</b></a>
</p>

---

## TL;DR

> **Diff-Kalman** is a hybrid Kalman-style filtering framework that introduces **difference-driven corrections** in both the prediction and update phases while preserving the recursive predict-update structure.

<p align="center">
  <img src="assets/diff_kalman_framework.png" width="100%" alt="Diff-Kalman framework">
</p>

<p align="center">
  <em>Overview of the Diff-Kalman framework.</em>
</p>

## News

- **Sep. 2026** — Diff-Kalman was accepted to the **NeurIPS 2026 Main Track** as a poster.
- **Code release**: Model, training, evaluation and dataset preparation code are available below.

## Highlights

- **Difference-driven prediction.** A Transformer models historical states and first-order differences to predict a neural state increment.
- **Model-data fusion.** GSP-α fuses the neural increment with the model-based increment instead of replacing the dynamic model.
- **Structured filtering corrections.** GSP-P calibrates model-propagated uncertainty, while GSP-K corrects the Kalman gain through structured scaling.

## Method

Diff-Kalman retains a recursive Kalman-style prediction-update structure and introduces learned corrections in both phases.

| Phase | Component | Role |
|:--|:--|:--|
| **Prediction** | Transformer | Predicts a neural state increment from historical states and first-order differences. |
| **Prediction** | GSP-α | Fuses the neural and model-based state increments. |
| **Prediction** | GSP-P | Calibrates the model-propagated uncertainty while preserving its positive-semidefinite form. |
| **Update** | GSP-K | Corrects the Kalman gain using the innovation and prior uncertainty. |

## Experiments

The current manuscript evaluates Diff-Kalman on linear and nonlinear state-estimation settings.

| Setting | Dataset / System | Focus |
|:--|:--|:--|
| Linear | **MOT17 trajectories** | Motion state estimation |
| Nonlinear | **Lorenz dynamics** | Nonlinear and chaotic state estimation |

The paper also includes comparisons with classical and learning-based filtering methods, together with ablation and robustness studies.

## Implementation

This PyTorch refactor covers the V3_1 implementation for MOT17 and Lorenz.
It does not claim to reproduce all paper tables.

## Quick start

The MOT17 and Lorenz YAML files share the same model, train, loss and SwanLab keys.
Use `train.epochs` for MOT17 and `train.steps` for Lorenz window draws.
Leave the unused field as `null`.

Run from this directory with Python 3.10+ and PyTorch 2.5.1 or newer.
Install a PyTorch build matching your hardware, then run:

```bash
python -m pip install -r requirements.txt
python train.py --config configs/mot17.yaml --smoke
python train.py --config configs/lorenz.yaml
python train.py --mode val --weights runs/lorenz/train/weights/best_posterior.pt
python train.py --mode test --weights runs/lorenz/train/weights/best_posterior.pt
python train.py --resume runs/lorenz/train/weights/last.pt --steps 3500
```

The smoke check takes up to two real tracks and eight frames per split. It
uses a separate run directory and offline logging. Smoke checkpoints stay
marked as such during evaluation and resume. Their metrics are not benchmarks.

Each YAML is a complete experiment. Runs are numbered automatically. Use
`--no-swanlab` to disable tracking. SwanLab writes under the run directory
by default. To upload your own runs, configure your account and explicitly set
`swanlab.mode: cloud`. CSV logs, figures, YAML and checkpoints are local.

## Data

Data and run artifacts are ignored by Git. Only use trusted source archives.
The preparation scripts do not overwrite existing output files.

- **MOT17**: convert the existing `mot17_xywh_T*_train*_val*_test*.pt` archives,
  preserving the three splits. Boxes are clamped at zero. Velocity targets
  are consecutive box differences, with zero initial velocity. Select
  `T20.pt`, `T50.pt` or `T100.pt` in the YAML. Raw video extraction is not included.
- **Lorenz**: place the original six-tensor `Lorenze_xyz_T3000_train1000_val10_test10_r*.pt`
  archives in `data/lorenz`. Alternatively regenerate observations from the
  original `data_gen.pt` as below. The same clean trajectory is decimated
  from 1e-5 to 0.02 and reused across splits. Only observation noise changes.
  A new seed does not create independent trajectories. The filename suffix
  denotes variance. The generator uses its square root as the noise scale.

```bash
python -m datasets.mot17.prepare /path/to/MOT17/data
python -m datasets.lorenz.generate /path/to/data_gen.pt --variance 1 --seed 10
```

## Model API

```python
import torch
from models import DiffKalman, KalmanFilter
from datasets.lorenz import LorenzSystem

model = DiffKalman(LorenzSystem(), history_length=32, embedding_dim=128, hidden_dim=128)
# For trained inference instead:
# model = DiffKalman.from_checkpoint("runs/lorenz/train/weights/best_posterior.pt")
model.eval()
observations = torch.ones(2, 10, 3)  # [batch, time, observed dimensions]
with torch.inference_mode():
    outputs = model(observations)
    state = model.init_state(observations[:, 0])
    for y in observations.unbind(1):
        output, state = model.step(y, state)
    torch.testing.assert_close(outputs.posterior[:, -1], output.posterior)
```

`KalmanFilter(system)` provides the analytic KF/EKF. System files supply the
state transition, its propagation matrix and the measurement model.
`step` accepts optional `control`, `mask` and `dt`. Full-sequence calls take
`controls`, `initial_state`, `mask`, and `dt`. Use `iterate` for long streams.

## Lorenz windowed experiment

The default YAML targets the `lorenz_windowed_dim128_time` protocol. It is
separate from the older full-epoch settings. Use `--steps` for the total
number of window draws, including any completed draws when resuming.

1. At each of 3500 iterations, use a dedicated seeded CPU generator to draw
   32 IDs with replacement from all 1000 training samples. Independently
   draw 32 starts from 0 through 2744. Gather aligned 256-frame windows.
2. Reset each filter from the first observation of its window. Process all
   256 frames with one Adam update per frame (896,000 total). The history
   length is 32. The embedding and GRU hidden dimensions are both 128.
3. Validate on step 1, every 50 steps, and the last step. Process all 10
   sequences continuously for 3000 frames each. Process frame 0 but score
   only frames 1 through 2999. Unvalidated steps have blank validation fields.
4. The original windowed protocol uses the lowest validation posterior MSE
   as its primary selection. Re3 also reports the prior and joint selections
   separately, using the same full-length test protocol.

Windows can cover the entire underlying training trajectory. The experiment
tests longer continuous rollouts, not generalization to unseen time intervals
or independent trajectories. Matching the protocol does not guarantee
identical optimization across devices or PyTorch versions.

## Validation checkpoints and final test

Each run saves three checkpoint selections. Lower errors are better.

| Weights | Selection on validation data |
| --- | --- |
| `best_prior.pt` | Lowest prior MSE |
| `best_posterior.pt` | Lowest posterior MSE |
| `best_joint.pt` | First validation, then replace only when **both** MSEs strictly decrease relative to the previous joint record |

Joint selection does not require beating KF/EKF. It need not attain both
individual minima. Different files can legitimately refer to the same round.
For compatibility, `best.pt` mirrors the posterior pick for windowed training
and the joint pick for epoch training. Resume from `last.pt`.

After training, each frozen selection runs on the same test split. Read
`test/summary.csv` for the selected validation epoch or step and the test
scores, `test/metrics.json` for detailed metrics, and `test/<selection>/plots`
for trajectories. No test score is used for checkpoint selection. Set
`train.test_best: false` during tuning to skip the final test.

Prior and posterior errors are reported as MSE [dB] for MOT17 and Lorenz.

## Reproduction notes

- Source references in the research tree: `nn/diffkalman_kf.py` and
  `nn/diffkalman_ekf.py` (DiffKalmanV3_1), `nn/module/transformer.py`,
  `nn/module/Transformer_EncDec.py`, `DKCovLossV1`, and the original
  `dataset/MOT17` and `dataset/LorenzAtractor` parameters.
- Predict with the original Transformer, GSP-alpha and GSP-P. Add Q once
  after covariance scaling. GSP-K left-scales the analytic gain. Use that
  gain in both the state and Joseph covariance updates. KF/EKF baselines
  now use Joseph as well. Outputs include both gains, both covariances,
  the innovation and the three scaling outputs.
- The original GSP-P unused projection remains for state_dict compatibility.
  The GRU only consumes the weighted increment discrepancy. The state
  loss uses four components on MOT17 and three on Lorenz. The normalized
  covariance loss uses all eight and three respectively.
- Lorenz uses the original fifth-order local Taylor matrix and normalized
  GSP-P/K inputs. The config reflects the local code's float32 0.3873
  squared (about 0.15). **Paper Table 2 specifies 0.1**. Set `system.q_var`
  explicitly for that protocol. Choose `r_var` from 1, 0.1, 0.01, 0.001.
  Resuming uses the checkpoint's original configuration and sampling state.
- V3_1 initializes from the first observation and then processes it at t=0.
  The MOT KF starts with velocity 0.01, the Lorenz EKF with ones.
  MOT17 validates every epoch. Both experiments detach the recurrent state
  and update Adam at each time step.
- To evaluate a legacy V3_1 state_dict (not a pickled Python model), supply
  a matching YAML. The original Pipeline scores all frames. The separate
  MOT table script starts scoring at t=1 after processing t=0:

```bash
python train.py --mode test --weights path/to/best_model.pt --config configs/mot17.yaml --eval-start 1
python -m unittest discover -s tests
python -m tests.compare_legacy ../Diff-Kalman-Re
```

The final optional command requires the original source tree and prepared
MOT17 and Lorenz files. It checks the first ten steps on two validation
tracks, including initial weights, outputs, losses and gradients.

## Release status

No dataset or pretrained weight is bundled with the source.

## Citation

If you find this work useful, please consider citing our paper. BibTeX will be added after the camera-ready metadata is finalized.

## License

No license has been specified yet.

## Contact

For questions about the paper, implementation, or reproducibility, please open an issue in this repository.
