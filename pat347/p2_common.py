"""PAT-347 P2 shared Lorenz-63 code (numpy only). Functions are copied verbatim from pat347/p2_lorenz_oracle.py (gate 1) so that
regenerated data is bit-identical; p2_tail_audit.py asserts this against the saved gate-1 arrays.
Lorenz-63 sigma 10, rho 28, beta 8/3; sample interval dt = 0.01, RK4 with SUB substeps (default 10)."""
import numpy as np

SIG, RHO, BET, DT, SUB = 10.0, 28.0, 8.0 / 3.0, 0.01, 10
N_LIB = 100_000
LIB_SEED = 1                     # reference bank = gate-1 library (one trajectory, seed 1)


def f(x):
    return np.stack([SIG * (x[..., 1] - x[..., 0]), x[..., 0] * (RHO - x[..., 2]) - x[..., 1], x[..., 0] * x[..., 1] - BET * x[..., 2]], -1)


def jac(x):
    z = np.zeros(x.shape[:-1])
    return np.stack([np.stack([-SIG + z, SIG + z, z], -1), np.stack([RHO - x[..., 2], -1 + z, -x[..., 0]], -1),
                     np.stack([x[..., 1], x[..., 0], -BET + z], -1)], -2)


def rk4(x, J=None, sub=SUB):
    h = DT / sub
    for _ in range(sub):
        if J is None:
            k1 = f(x); k2 = f(x + h / 2 * k1); k3 = f(x + h / 2 * k2); k4 = f(x + h * k3)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        else:
            def g(x, J):
                return f(x), jac(x) @ J
            k1 = g(x, J); k2 = g(x + h / 2 * k1[0], J + h / 2 * k1[1]); k3 = g(x + h / 2 * k2[0], J + h / 2 * k2[1])
            k4 = g(x + h * k3[0], J + h * k3[1])
            x = x + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); J = J + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return x if J is None else (x, J)


def traj(x0, n, sub=SUB):
    out = np.empty((n,) + x0.shape)
    x = x0
    for i in range(n):
        out[i] = x; x = rk4(x, sub=sub)
    return out


def start(rng, m):
    return traj(rng.normal(0, 1, (m, 3)) + np.array([0, 0, 25.0]), 5000)[-1]


def library(n=N_LIB, hmax=200):
    """reference bank: lib[:n] are candidate states, lib[j + h] (h <= hmax) their continuations. Nested in n (same seed)."""
    return traj(start(np.random.default_rng(LIB_SEED), 1), n + hmax)[:, 0]


def queries(seed, n_traj, H, n_q=20, gap=50):
    """n_traj independent trajectories (burn-in 5000 from a random start), n_q query states every `gap` samples, truth x_1..x_H.
    Returns X0 [n_traj*n_q, 3], Xh [.., H, 3], traj_id [..] (query-major by trajectory, same layout as gate 1)."""
    T = traj(start(np.random.default_rng(seed), n_traj), gap * (n_q - 1) + H + 1)
    q_idx = np.arange(n_q) * gap
    X0 = T[q_idx].transpose(1, 0, 2).reshape(-1, 3)
    Xh = np.stack([T[q_idx + h] for h in range(1, H + 1)], 0).transpose(2, 1, 0, 3).reshape(-1, H, 3)
    return X0, Xh, np.repeat(np.arange(n_traj), n_q)


def nearest(Q, cand, chunk=200):
    """exact Euclidean nearest neighbour (same brute force as gate 1)."""
    nn = np.empty(len(Q), dtype=np.int64)
    for i in range(0, len(Q), chunk):
        d = ((Q[i:i + chunk, None, :] - cand[None]) ** 2).sum(-1)
        nn[i:i + chunk] = d.argmin(1)
    return nn


def tangent(a0, d0, H, sub=SUB, ah=None):
    """J_h(a0) delta0 for h = 1..H by integrating the variational equation along the reference from a0. If ah (the library
    continuation) is given, asserts the re-integrated reference reproduces it (reference drift check)."""
    x, J = a0.copy(), np.broadcast_to(np.eye(3), (len(a0), 3, 3)).copy()
    Jd = np.empty((len(a0), H, 3))
    Js = np.empty((len(a0), H, 3, 3))
    for h in range(H):
        x, J = rk4(x, J, sub=sub)
        if ah is not None:
            drift = float(np.abs(x - ah[:, h]).max())
            assert drift < 1e-6 * (1 + h), f'reference drift {drift} at h {h + 1}'
        Jd[:, h] = (J @ d0[..., None])[..., 0]
        Js[:, h] = J
    return Jd, Js


boot_rng = np.random.default_rng(0)


def ratio_ci(num, den, tid, n_traj, n=2000, rng=None):
    """ratio of sums num/den with a paired bootstrap over independent trajectories (num, den per query)."""
    rng = boot_rng if rng is None else rng
    a = np.bincount(tid, weights=num, minlength=n_traj)
    b = np.bincount(tid, weights=den, minlength=n_traj)
    i = rng.integers(0, n_traj, (n, n_traj))
    return a.sum() / b.sum(), np.percentile(a[i].sum(1) / b[i].sum(1), [2.5, 97.5])
