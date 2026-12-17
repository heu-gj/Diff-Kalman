"""Independent NumPy reference. Right-local orientation errors (Sola, arXiv:1711.02508).
Nominal: position, velocity, wxyz, gyro bias, accel bias. Error: dp,dv,dtheta,dbg,dba.
"""
import numpy as np

I3 = np.eye(3)
I15 = np.eye(15)
GRAVITY = np.array([0., 0., -9.81])


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def rotation(q):
    s = skew(q[1:])
    return I3 + 2 * (q[0] * s + s @ s)


def right_jacobian(phi):
    a = np.linalg.norm(phi)
    s = skew(phi)
    if a < 1e-4:
        return I3 - 0.5 * s + (s @ s) / 6
    return I3 - (1 - np.cos(a)) / a**2 * s + (a - np.sin(a)) / a**3 * (s @ s)


def rotate(q, phi):
    half = np.linalg.norm(phi) / 2
    v = phi * (0.5 if half < 1e-10 else 0.5 * np.sin(half) / half)
    w = np.cos(half)
    out = np.empty(4)
    out[0] = q[0] * w - q[1:] @ v
    out[1:] = q[0] * v + w * q[1:] + skew(q[1:]) @ v
    return out / np.linalg.norm(out)


def inject(x, dx):
    y = x.copy()
    y[:6] += dx[:6]
    y[6:10] = rotate(x[6:10], dx[6:9])
    y[10:] += dx[9:]
    return y


def propagate(x, gyro, accel, dt, linearize=True):
    """One midpoint interval. Inputs are averages of adjacent sensor readings."""
    phi = (gyro - x[10:13]) * dt
    force = accel - x[13:16]
    mid = rotation(rotate(x[6:10], phi / 2))
    a = mid @ force + GRAVITY
    y = x.copy()
    y[:3] += x[3:6] * dt + 0.5 * a * dt**2
    y[3:6] += a * dt
    y[6:10] = rotate(x[6:10], phi)
    if not linearize:
        return y

    # Differentiate the same midpoint rotation used in the nominal propagation.
    half_inv = rotation(rotate(np.array([1., 0., 0., 0.]), -phi / 2))
    da = -mid @ skew(force)
    F = I15.copy()
    F[3:6, 6:9] = dt * da @ half_inv
    F[3:6, 9:12] = -0.5 * dt**2 * da @ right_jacobian(phi / 2)
    F[3:6, 12:] = -dt * mid
    F[:3, 3:6] = dt * I3
    F[:3, 6:] = 0.5 * dt * F[3:6, 6:]
    F[6:9, 6:9] = half_inv @ half_inv
    F[6:9, 9:12] = -dt * right_jacobian(phi)
    return y, F


def predict_covariance(P, F, dt, noise):
    # White rate noise enters like bias error; random walks enter at interval end.
    gyro, accel, bg, ba = noise
    G = F[:, 9:].copy()
    G[9:] = 0
    G[:, :3] *= gyro
    G[:, 3:] *= accel
    cov = F @ P @ F.T + (G @ G.T) / dt
    cov[9:12, 9:12] += dt * bg**2 * I3
    cov[12:, 12:] += dt * ba**2 * I3
    return (cov + cov.T) / 2


def update(x, P, z, sigma):
    R = sigma**2 * I3
    K = np.linalg.solve(P[:3, :3] + R, P[:3, :]).T
    dx = K @ (z - x[:3])
    A = I15.copy()
    A[:, :3] -= K
    cov = A @ P @ A.T + K @ R @ K.T
    reset = I15.copy()
    reset[6:9, 6:9] = right_jacobian(dx[6:9])
    cov = reset @ cov @ reset.T
    return inject(x, dx), (cov + cov.T) / 2
