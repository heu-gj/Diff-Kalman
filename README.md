<h1 align="center">Diff-Kalman</h1>
<h3 align="center">Difference-Driven Learning for Structure-Preserving Kalman Filtering</h3>

<p align="center">
  <img src="https://img.shields.io/badge/NeurIPS_2026-Main_Track_%C2%B7_Poster-6554C0?style=flat-square" alt="NeurIPS 2026 Main Track · Poster">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.5.1%2B-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch 2.5.1+">
</p>

<p align="center">
  <a href="#news">News</a> ·
  <a href="#overview">Overview</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#data-preparation">Data</a> ·
  <a href="#training">Training</a> ·
  <a href="#evaluation">Evaluation</a>
</p>

## News

- 🛰️ **Dec 2026** · [NCLT Wheel-GPS fusion](#nclt-wheel-gps-fusion) is now available for training and evaluation.
- 🚀 **Dec 2026** · We released the [PyTorch implementation](models/diff_kalman.py) and [experiment configs](configs) for MOT17 and Lorenz.
- 🎉 **Sep 2026** · Diff-Kalman was accepted to the **NeurIPS 2026 Main Track** as a poster.

## Overview

**Diff-Kalman** learns corrections within the Kalman filter’s prediction and update steps. A Transformer predicts state increments from past estimates and their first differences.

![Diff-Kalman prediction and update framework](assets/diff_kalman_framework.png)

**Prediction.** GSP-α blends the predicted increment with the model-based increment, while GSP-P rescales the propagated covariance.

**Update.** GSP-K adjusts the analytic Kalman gain to control how strongly the observation corrects the prediction.

## Installation

```bash
git clone https://github.com/heu-gj/Diff-Kalman.git
cd Diff-Kalman
python -m pip install -r requirements.txt
```

## Data Preparation

**MOT17 and Lorenz:** [Google Drive](https://drive.google.com/drive/folders/1OZKdJlL2FFVkafsy_Qr2VIoqMSM_wFYq?usp=drive_link) · [Baidu Netdisk](https://pan.baidu.com/s/1pGayZ9-VWmhpH0epIiILcw) (extraction code: `vrus`)

Place the prepared `.pt` files in the directories below. No preprocessing is required for these files.

| Dataset | Directory | Configuration |
| --- | --- | --- |
| MOT17 | `data/mot17/` | Set `data.file` in [mot17.yaml](configs/mot17.yaml) to `T20.pt`, `T50.pt`, or `T100.pt` (default). |
| Lorenz | `data/lorenz/` | Set `system.r_var` in [lorenz.yaml](configs/lorenz.yaml) to match the filename suffix (e.g., `r1.pt` → `1`). |
| NCLT | `data/nclt/` | Use the non-RTK splits with `data.use_rtk: false` in [nclt.yaml](configs/nclt.yaml). |

### NCLT Wheel-GPS Fusion

Download `train.pt`, `val.pt`, and `test.pt` from [FilterNet’s NCLT Fusion dataset](https://github.com/SongJgit/filternet/tree/master/data/nclt_fusion) into `data/nclt/`. The splits contain 22 training, 2 validation, and 3 test trajectories.

Wheel odometry drives the prediction. GPS fixes correct the position when available; otherwise, the filter retains the prediction.

<details>
<summary>Optional: prepare MOT17 and Lorenz yourself</summary>

### MOT17

Convert preprocessed bounding-box tracks (`mot17_xywh_T*_train*_val*_test*.pt`) to `data/mot17/`. The converter expects tracks, not raw video.

```bash
python -m datasets.mot17.prepare /path/to/mot17_tracks
```

### Lorenz

Generate noisy observations from a clean Lorenz trajectory (`data_gen.pt`). The splits share the same trajectory and differ in observation noise.

```bash
python -m datasets.lorenz.generate /path/to/data_gen.pt --variance 1 --seed 10
```

Match `--variance` to `system.r_var` in [lorenz.yaml](configs/lorenz.yaml): `1`, `0.1`, `0.01`, or `0.001` for 0, 10, 20, or 30 dB, respectively.

</details>

## Training

| Experiment | Filter | Training | Validation and test |
| --- | --- | --- | --- |
| [MOT17](configs/mot17.yaml) | KF | 300 epochs | Full tracks |
| [Lorenz](configs/lorenz.yaml) | EKF | 3,500 random batches of 256-step windows | Full 3,000-step sequences |
| [NCLT](configs/nclt.yaml) | EKF | 100 epochs, 100-step windows | Full trajectories |

```bash
python train.py --config configs/mot17.yaml
python train.py --config configs/lorenz.yaml
python train.py --config configs/nclt.yaml
```

Runs are saved under `runs/<dataset>/train*`. Add `--no-swanlab` to disable experiment tracking.

## Evaluation

Training automatically evaluates three validation-selected checkpoints on the test set. The summary in `test/summary.csv` reports prior and posterior errors for each checkpoint. Lower is better.

- **MOT17 and Lorenz:** MSE in dB.
- **NCLT:** Position RMSE in meters (All). Squared errors are pooled across both position coordinates and all time steps before taking the square root.

| Checkpoint | Validation criterion |
| --- | --- |
| `best_prior.pt` | Lowest prior MSE |
| `best_posterior.pt` | Lowest posterior MSE |
| `best_joint.pt` | Both MSEs improve over the previous joint checkpoint |

To evaluate a saved checkpoint, replace the path below with your run's checkpoint path.

```bash
python train.py --mode val --weights runs/lorenz/train/weights/best_posterior.pt
python train.py --mode test --weights runs/lorenz/train/weights/best_posterior.pt
python train.py --mode test --weights runs/nclt/train/weights/best_posterior.pt
```

## Acknowledgements

We thank the [KalmanNet](https://github.com/KalmanNet/KalmanNet_TSP) team for sharing the decimated Lorenz protocol and the [FilterNet](https://github.com/SongJgit/filternet) team for providing the NCLT Wheel-GPS fusion benchmark.
