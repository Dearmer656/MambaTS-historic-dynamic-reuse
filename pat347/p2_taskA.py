"""PAT-347 Lorenz Task A (review b51299e3; task 021a089f): failure attribution without retraining. Report only (no pass/fail).
1. Non-expansive lower bound. Any estimator with |dhat_h| <= |delta_0| (PaTH: |I - beta w w^T|_2 <= 1; identity: equality) obeys
   |delta_h - dhat_h|^2 >= max(0, |delta_h| - |delta_0|)^2, so its per-(query, lead) MSE (mean over 3 coordinates) is >= LB_h / 3.
   Reported on test (seed 100) overall, per lead range and for growth / shrink queries (|delta_H| > |delta_0|), with the actual
   PaTH and identity MSE and LB / MSE. Asserts that the saved PaTH predictions are non-expansive and that MSE >= LB everywhere.
2. Difficulty distributions on train / val / test: retrieve and identity MSE / MAE, tangent MSE, |delta_0| quantiles,
   per-query true deviation energy mean_h |delta_h|^2 quantiles, top-1% query share of SSE (same definition for every method).
   Learned arms: test only (the earlier runs saved test predictions, no checkpoints; Task B retrains with checkpoints).
usage: python pat347/p2_taskA.py  (numpy; CPU)"""
import json

import numpy as np

from p2_common import tangent

z = np.load('pat347/p2/learn/data.npz')
L = 'pat347/p2/learn'
SEGS = ((0, 10), (10, 25), (25, 50))
out = {}

# ---- 1. lower bound on test ----
d0 = z['test_d0']
dev = z['test_x'] - z['test_a'][:, 1:]                                         # true deviation delta_h [Q, H, 3]
nd, n0 = np.linalg.norm(dev, axis=-1), np.linalg.norm(d0, axis=1)[:, None]
LB = np.maximum(0.0, nd - n0) ** 2 / 3                                          # [Q, H]
grow = nd[:, -1] > n0[:, 0]
P = {'identity': np.repeat(d0[:, None], dev.shape[1], 1)}
for s in range(3):
    P[f'path_s{s}'] = np.load(f'{L}/path_s{s}.npz')['dh'].astype(np.float64)
    assert (np.linalg.norm(P[f'path_s{s}'], axis=-1) <= n0 * (1 + 1e-5) + 1e-7).all(), 'saved PaTH prediction expands'
se = {k: ((v - dev) ** 2).mean(-1) for k, v in P.items()}
for k, v in se.items():
    assert (v >= LB - 1e-6 * (1 + LB)).all(), f'{k} below the non-expansive bound'
se['path'] = np.mean([se[f'path_s{s}'] for s in range(3)], 0)
print('== 1. non-expansive lower bound (test, seed 100, H 50); MSE averaged over 3 coordinates')
rows = {}
for name, m in (('all', np.ones(len(d0), bool)), ('growth', grow), ('shrink', ~grow)):
    for lo, hi in ((0, 50),) + SEGS:
        lb = float(LB[m, lo:hi].mean())
        r = dict(n=int(m.sum()), LB=lb, path=float(se['path'][m, lo:hi].mean()), identity=float(se['identity'][m, lo:hi].mean()))
        r['LB_over_path'], r['LB_over_identity'] = lb / r['path'], lb / r['identity']
        rows[f'{name}_h{lo + 1}-{hi}'] = r
        print(f'  {name:6s} (n {r["n"]:4d}) h{lo + 1:2d}-{hi:2d}: LB {lb:.6f} | PaTH {r["path"]:.6f} (LB/PaTH {r["LB_over_path"]:.3f}) | '
              f'identity {r["identity"]:.6f} (LB/identity {r["LB_over_identity"]:.3f})', flush=True)
out['lower_bound'] = rows

# ---- 2. difficulty distributions ----
print('\n== 2. per split: retrieve / identity / tangent, |delta0|, true deviation energy, top-1% share of SSE')


def top1(sq):
    t = np.sort(sq.sum(1))[::-1]
    return float(t[:max(1, len(t) // 100)].sum() / t.sum())


dist = {}
for sp in ('train', 'val', 'test'):
    a, d0s, x = z[f'{sp}_a'], z[f'{sp}_d0'], z[f'{sp}_x']
    dv = x - a[:, 1:]
    Jd, _ = tangent(a[:, 0], d0s, dv.shape[1], ah=a[:, 1:])
    E = {'retrieve': dv, 'identity': dv - d0s[:, None], 'tangent': dv - Jd}
    r = {}
    for k, e in E.items():
        sq = (e ** 2).mean(-1)
        r[k] = dict(mse=float(sq.mean()), mae=float(np.abs(e).mean()), top1pct=top1(sq))
    q = [.5, .9, .99, 1]
    r['d0_q'] = np.quantile(np.linalg.norm(d0s, axis=1), q).tolist()
    r['energy_q'] = np.quantile((np.linalg.norm(dv, axis=-1) ** 2).mean(1), q).tolist()
    r['growth_frac'] = float((np.linalg.norm(dv[:, -1], axis=-1) > np.linalg.norm(d0s, axis=1)).mean())
    dist[sp] = r
    print(f'  {sp:5s} (Q {len(d0s)}): ' + ' | '.join(f'{k} MSE {v["mse"]:.5f} MAE {v["mae"]:.5f} top1% {100 * v["top1pct"]:.1f}%'
                                                    for k, v in r.items() if isinstance(v, dict)), flush=True)
    print(f'        |delta0| q50/90/99/max {np.round(r["d0_q"], 4).tolist()} | energy mean_h |delta_h|^2 q50/90/99/max '
          f'{[float(f"{v:.3g}") for v in r["energy_q"]]} | growth fraction {r["growth_frac"]:.3f}', flush=True)
out['splits'] = dist
te = np.load(f'{L}/test_errors.npz')
lt = {k[3:]: dict(mse=float(te[k].mean()), top1pct=top1(te[k])) for k in te.files if k.startswith('se_')}
print('  test, every arm (same top-1% definition): ' + ' | '.join(f'{k} {v["mse"]:.5f} ({100 * v["top1pct"]:.1f}%)' for k, v in lt.items()))
out['test_arms'] = lt
json.dump(out, open('pat347/p2/taskA.json', 'w'), indent=1)
print('saved pat347/p2/taskA.json')
