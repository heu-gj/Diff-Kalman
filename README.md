<h1 align="center">Diff-Kalman</h1>
<h3 align="center">Difference-Driven Learning for Structure-Preserving Kalman Filtering</h3>

<p align="center">
  <strong>NeurIPS 2026 Main Track · Poster</strong>
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#data-preparation">Data</a> ·
  <a href="#training">Training</a> ·
  <a href="#evaluation">Evaluation</a>
</p>

**Diff-Kalman** learns how to correct a Kalman filter while retaining its recursive prediction and update structure. A Transformer predicts state increments from past estimates and their first differences. Three recurrent modules fuse the learned and model-based increments, rescale the propagated covariance, and adjust the analytic Kalman gain.

![Diff-Kalman prediction and update framework](assets/diff_kalman_framework.png)

## Installation

Use Python 3.10+ and PyTorch 2.5.1+.

```bash
git clone https://github.com/heu-gj/Diff-Kalman.git
cd Diff-Kalman
python -m pip install -r requirements.txt
```

## Data Preparation

The repository does not include datasets. Prepare only the experiment you plan to run.

### MOT17

Convert preprocessed bounding-box tracks (`mot17_xywh_T*_train*_val*_test*.pt`) to `data/mot17/`. The converter expects tracks, not raw video.

```bash
python -m datasets.mot17.prepare /path/to/mot17_tracks
```

Set `data.file` in [mot17.yaml](configs/mot17.yaml) to the generated file: `T20.pt`, `T50.pt`, or `T100.pt` (default).

### Lorenz

Generate noisy observations from a clean Lorenz trajectory (`data_gen.pt`). The splits share the same trajectory and differ in observation noise.

```bash
python -m datasets.lorenz.generate /path/to/data_gen.pt --variance 1 --seed 10
```

Match `--variance` to `system.r_var` in [lorenz.yaml](configs/lorenz.yaml): `1`, `0.1`, `0.01`, or `0.001` for 0, 10, 20, or 30 dB, respectively.

> **Table 2:** Set `system.q_var` to `0.1` for the process noise variance reported in the paper. The default is approximately `0.15`.

## Training

| Experiment | Filter | Training | Validation and test |
| --- | --- | --- | --- |
| [MOT17](configs/mot17.yaml) | KF | 300 epochs | Full tracks |
| [Lorenz](configs/lorenz.yaml) | EKF | 3,500 random batches of 256-step windows | Full 3,000-step sequences |

```bash
python train.py --config configs/mot17.yaml
python train.py --config configs/lorenz.yaml
```

Runs are saved under `runs/<dataset>/train*`. Add `--no-swanlab` to disable experiment tracking.

## Evaluation

Training automatically evaluates three validation-selected checkpoints on the test set. Results include prior and posterior MSE in dB (lower is better) for Diff-Kalman and the corresponding KF or EKF baseline.

| Checkpoint | Validation criterion |
| --- | --- |
| `best_prior.pt` | Lowest prior MSE |
| `best_posterior.pt` | Lowest posterior MSE |
| `best_joint.pt` | Both MSEs improve over the previous joint checkpoint |

To evaluate a saved checkpoint, replace the path below with your run's checkpoint path.

```bash
python train.py --mode val --weights runs/lorenz/train/weights/best_posterior.pt
python train.py --mode test --weights runs/lorenz/train/weights/best_posterior.pt
```
