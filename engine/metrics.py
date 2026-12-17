"""Accumulate per-step means weighted by batch size, convert to dB only at the end."""
import math

import torch

from utils.inertial import difference, rotation


class Metrics:
    def __init__(self, distance=False):
        self.distance = distance
        self.total = {}
        self.count = 0

    def add(self, output, parts, baseline=None, target=None):
        values = dict(parts)
        if self.distance:
            for prefix, item in (("", output), ("kf_", baseline)):
                if item is not None:
                    err = difference(item.posterior.detach(), target)
                    values[prefix + "velocity"] = err[:, 3:6].square().sum(-1).mean()
                    values[prefix + "attitude"] = err[:, 6:9].rad2deg().square().sum(-1).mean()
        for key in ("alpha", "scale_p", "scale_k"):
            tensor = getattr(output, key)
            if tensor is not None:
                if key != "alpha":
                    tensor = tensor.diagonal(dim1=-2, dim2=-1)
                values[key] = tensor.detach().mean()
        if baseline is not None:
            for key in ("prior", "posterior"):
                truth = target[:, :3] if self.distance else target
                estimate = getattr(baseline, key)[:, :truth.size(1)]
                squared = (estimate - truth).square()
                values["kf_" + key] = squared.sum(-1).mean() if self.distance else squared.mean()
        batch = output.prior.size(0)
        self.count += batch
        for key, value in values.items():
            self.total[key] = self.total.get(key, 0.0) + value.detach().double() * batch

    def means(self):
        if not self.count:
            raise ValueError("Empty split")
        means = {k: float(v / self.count) for k, v in self.total.items()}
        if not all(math.isfinite(x) for x in means.values()):
            raise FloatingPointError(f"Non-finite metrics: {means}")
        return means

    def result(self):
        means = self.means()
        for key in ("velocity", "attitude", "kf_velocity", "kf_attitude"):
            if key in means:
                means[key + "_rmse"] = math.sqrt(means[key])
        for key in ("prior", "posterior", "kf_prior", "kf_posterior"):
            if key in means:
                means[key + "_db"] = 10 * math.log10(max(means[key], 1e-30))
                means[key + "_rmse"] = math.sqrt(means[key])
        return means


def quadratic(error, cov):
    """Mahalanobis distances; report invalid covariance separately, never jitter it."""
    L, info = torch.linalg.cholesky_ex(cov)
    valid = info == 0
    e = error[valid].unsqueeze(-1)
    return torch.linalg.solve_triangular(L[valid], e, upper=False).square().sum((1, 2))


def trajectory_errors(x, truth, hz):
    """SE(3)-aligned ATE and unaligned relative pose errors, one track at a time."""
    p, g = x[:, :3], truth[:, :3]
    a, b = p - p.mean(0), g - g.mean(0)
    if len(p) >= 3:
        U, _, V = torch.linalg.svd(a.T @ b)
        U[:, -1] *= torch.linalg.det(U @ V).sign()
        yield "ate_m", (a @ U @ V - b).norm(dim=1)
    R, G = rotation(x[:, 6:10]), rotation(truth[:, 6:10])
    start = torch.arange(len(p))
    path = torch.cat((g.new_zeros(1), g.diff(dim=0).norm(dim=1).cumsum(0)))
    for distance in (None, 3, 5, 10):
        end = start + hz if distance is None else torch.searchsorted(path, path + distance)
        valid = end < len(p)
        i, j = start[valid], end[valid]
        if not len(i):
            continue
        dp = R[i].mT @ (p[j]-p[i]).unsqueeze(-1)
        dg = G[i].mT @ (g[j]-g[i]).unsqueeze(-1)
        if distance is None:
            yield "rpe_m", (dp-dg).norm(dim=(1, 2))
            relative = (G[i].mT @ G[j]).mT @ (R[i].mT @ R[j])
            cosine = (relative.diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2
            yield "rpe_deg", cosine.clamp(-1, 1).acos().rad2deg()
        else:
            yield f"rte_{distance}m", (dp-dg).norm(dim=(1, 2))


class InertialReport:
    """Pool squared errors/counts, not per-sequence RMSEs. Test only."""

    def __init__(self, hz, R):
        self.hz = hz
        self.R = R.cpu()
        self.totals = {}
        self.sequences = {}

    def add(self, name, targets, outputs, prefix=""):
        def stack(field):
            return torch.cat([getattr(o, field) for o in outputs]).cpu()

        row = self.sequences.setdefault(name, {})

        def record(key, values, rms=True):
            key = prefix + key
            row[key + "_count"] = len(values)
            if not len(values):
                return
            total = (values.square() if rms else values).sum().item()
            row[key] = math.sqrt(total / len(values)) if rms else total / len(values)
            previous, count, _ = self.totals.get(key, (0., 0, rms))
            self.totals[key] = (previous + total, count + len(values), rms)

        truth = targets.cpu()
        for stage in ("prior", "posterior"):
            state = stack(stage)
            error = difference(truth, state)
            for k, segment in zip(("position_m", "velocity_m_s", "rotation_deg",
                                   "gyro_rad_s", "accel_m_s2"), error.split(3, -1)):
                record(stage + "_" + k, (segment.rad2deg() if k == "rotation_deg" else segment).norm(dim=1))

        for key, values in trajectory_errors(state, truth, self.hz):
            record(key, values)
        S = stack("prior_covariance")[:, :3, :3] + self.R
        record("nis", quadratic(stack("innovation"), S), False)
        P = stack("posterior_covariance")
        for key, section in (("position", slice(3)), ("velocity", slice(3, 6)),
                             ("rotation", slice(6, 9)), ("full", slice(None))):
            nees = quadratic(error[:, section], P[:, section, section])
            record("nees_" + key, nees, False)
            if key == "position":
                record("coverage95_pct", (nees <= 7.8147279).double()*100, False)
        record("psd_pct", (torch.linalg.eigvalsh(P)[:, 0] >= -1e-10).double()*100, False)

    def result(self):
        values = {key: math.sqrt(s/n) if rms else s/n for key, (s, n, rms) in self.totals.items()}
        values.update({key + "_count": n for key, (_, n, _) in self.totals.items()})
        return values
