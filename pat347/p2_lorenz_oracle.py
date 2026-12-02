"""PAT-347 P2 gate 1: is there usable deviation transport along a natural retrieved reference trajectory? (Lorenz-63, full state)
Plan: Linear comment 2ea27f7e. Fixed before any number was seen (2026-12-03):
  system: Lorenz-63 sigma 10, rho 28, beta 8/3; sample interval dt = 0.01, RK4 with 10 substeps (state and variational equation
          dJ/dt = Df(a(t)) J, J(0) = I, integrated along the reference). Burn-in 5000 samples from a random start.
  library: one independent trajectory of N_lib samples (N_lib in 1e4, 1e5, 1e6); candidates need their h-step continuation inside it.
  queries: 200 independent test trajectories x 20 query states (every 50 samples); truth x_h, h = 1..200 (200 samples = 2 time units,
          ~1.8 Lyapunov times, lambda_max ~ 0.906).
  natural neighbour: nearest library state a_0 to the query x_0 (Euclidean, full state); no use of the query's future.
  predictions: P0 = a_h ; P1 = a_h + delta_0 ; P2 (oracle) = a_h + J_h(a_0) delta_0, delta_0 = x_0 - a_0.
  gate (target range = N_lib 1e5, h <= 100): pass iff MSE(P2) / min(MSE(P0), MSE(P1)) <= 0.9 with the 95% bootstrap CI (over the
          200 independent test trajectories, 2000 resamples) below 1, for both MSE and MAE. Buckets by |delta_0| quartile and lead
          range (1-25, 26-50, 51-100, 101-200) and the other library sizes are reported without pass/fail (applicability boundary).
usage: python pat347/p2_lorenz_oracle.py  (numpy only; CPU)"""
import json

import numpy as np

SIG, RHO, BET, DT, SUB, HMAX = 10.0, 28.0, 8.0 / 3.0, 0.01, 10, 200


def f(x):
    return np.stack([SIG * (x[..., 1] - x[..., 0]), x[..., 0] * (RHO - x[..., 2]) - x[..., 1], x[..., 0] * x[..., 1] - BET * x[..., 2]], -1)


def jac(x):
    z = np.zeros(x.shape[:-1])
    return np.stack([np.stack([-SIG + z, SIG + z, z], -1), np.stack([RHO - x[..., 2], -1 + z, -x[..., 0]], -1),
                     np.stack([x[..., 1], x[..., 0], -BET + z], -1)], -2)


def rk4(x, J=None):
    h = DT / SUB
    for _ in range(SUB):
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


def traj(x0, n):
    out = np.empty((n,) + x0.shape)
    x = x0
    for i in range(n):
        out[i] = x; x = rk4(x)
    return out


def start(rng, m):
    return traj(rng.normal(0, 1, (m, 3)) + np.array([0, 0, 25.0]), 5000)[-1]


rng = np.random.default_rng(0)
# test trajectories: 200 x (burn-in, then 20 queries every 50 samples + HMAX continuation)
T = traj(start(rng, 200), 50 * 19 + HMAX + 1)                                 # [n, 200, 3]
q_idx = np.arange(20) * 50
X0 = T[q_idx].transpose(1, 0, 2).reshape(-1, 3)                               # [4000, 3], query-major by trajectory
Xh = np.stack([T[q_idx + h] for h in range(1, HMAX + 1)], 0).transpose(2, 1, 0, 3).reshape(-1, HMAX, 3)
traj_id = np.repeat(np.arange(200), 20)
res = {}
for N in (10_000, 100_000, 1_000_000):
    lib = traj(start(np.random.default_rng(1), 1), N + HMAX)[:, 0]          # [N + HMAX, 3]
    cand = lib[:N]
    # nearest neighbour (chunked brute force on full state)
    nn = np.empty(len(X0), dtype=np.int64)
    for i in range(0, len(X0), 200):
        d = ((X0[i:i + 200, None, :] - cand[None]) ** 2).sum(-1)
        nn[i:i + 200] = d.argmin(1)
    a0 = cand[nn]
    d0 = X0 - a0
    ah = np.stack([lib[nn + h] for h in range(1, HMAX + 1)], 1)               # [Q, HMAX, 3]
    # tangent propagator along the reference (re-integrated from a0; check it tracks the library)
    x, J = a0.copy(), np.broadcast_to(np.eye(3), (len(a0), 3, 3)).copy()
    Jd = np.empty((len(a0), HMAX, 3))
    drift = 0.0
    for h in range(HMAX):
        x, J = rk4(x, J)
        drift = max(drift, float(np.abs(x - ah[:, h]).max()))
        Jd[:, h] = (J @ d0[..., None])[..., 0]
    P = {'P0': ah, 'P1': ah + d0[:, None], 'P2': ah + Jd}
    se = {k: ((v - Xh) ** 2).mean(-1) for k, v in P.items()}                 # [Q, HMAX]
    ae = {k: np.abs(v - Xh).mean(-1) for k, v in P.items()}
    res[N] = dict(nd=np.linalg.norm(d0, axis=1), se=se, ae=ae)
    print(f'N_lib {N}: median |delta0| {np.median(res[N]["nd"]):.4f}, re-integrated reference drift (max |x - lib|, includes chaos '
          f'over 200 steps) {drift:.2e}', flush=True)

boot = np.random.default_rng(0)


def ratio_ci(err, sel_h, mask=None, n=2000):
    """per-trajectory sums -> ratio of P2 to the better of P0/P1 (chosen on the full sample), CI over trajectories."""
    m = np.ones(len(traj_id), bool) if mask is None else mask
    tot = {k: np.bincount(traj_id[m], weights=v[m][:, sel_h].mean(1), minlength=200) for k, v in err.items()}
    cnt = np.bincount(traj_id[m], minlength=200).astype(float)
    base = 'P0' if tot['P0'].sum() <= tot['P1'].sum() else 'P1'
    r = tot['P2'].sum() / tot[base].sum()
    i = boot.integers(0, 200, (n, 200))
    rb = tot['P2'][i].sum(1) / tot[base][i].sum(1)
    mean = {k: v.sum() / cnt.sum() for k, v in tot.items()}
    return r, np.percentile(rb, [2.5, 97.5]), base, mean


out = {}
H100 = np.arange(100)
for N, z in res.items():
    for metric in ('se', 'ae'):
        r, ci, base, mean = ratio_ci(z[metric], H100)
        out[f'{N}_{metric}_h1-100'] = dict(ratio=r, ci=list(ci), base=base, **{k: float(v) for k, v in mean.items()})
        print(f'N_lib {N:>8} {"MSE" if metric == "se" else "MAE"} h1-100: P0 {mean["P0"]:.4f} P1 {mean["P1"]:.4f} P2 {mean["P2"]:.4f} | '
              f'P2/{base} {r:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]', flush=True)
    q = np.quantile(z['nd'], [0, .25, .5, .75, 1])
    for metric in ('se', 'ae'):
        for lo, hi, nm in ((0, 25, '1-25'), (25, 50, '26-50'), (50, 100, '51-100'), (100, 200, '101-200')):
            row = []
            for b in range(4):
                mk = (z['nd'] >= q[b]) & (z['nd'] <= q[b + 1])
                r, ci, base, mean = ratio_ci(z[metric], np.arange(lo, hi), mk)
                row.append(f'{r:.2f} [{ci[0]:.2f},{ci[1]:.2f}] vs {base}')
                out[f'{N}_{metric}_h{nm}_q{b + 1}'] = dict(ratio=r, ci=list(ci), base=base, dlo=float(q[b]), dhi=float(q[b + 1]))
            print(f'  {"MSE" if metric == "se" else "MAE"} h{nm:>7} |d0| quartiles {np.round(q, 3).tolist()}: ' + ' | '.join(row), flush=True)
g = out['100000_se_h1-100'], out['100000_ae_h1-100']
gate = all(x['ratio'] <= 0.9 and x['ci'][1] < 1 for x in g)
print(f'GATE 1 (N_lib 1e5, h <= 100, MSE and MAE): {"PASS" if gate else "FAIL"}')
json.dump(out, open('pat347/p2/lorenz_oracle.json', 'w'), indent=1)
np.savez('pat347/p2/lorenz_oracle.npz', **{f'{N}_{k}_{p}': v for N, z in res.items() for k in ('se', 'ae') for p, v in z[k].items()},
         **{f'{N}_nd': z['nd'] for N, z in res.items()})
