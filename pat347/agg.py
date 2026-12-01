"""PAT-347 aggregation. Metric: mean over H in 96/192/336/720 of the test MSE. Paired bootstrap (300, seed 0) over test windows,
resampled per H with the same indices for both arms. Reports (B - A) / A in % with 95% CI.
usage: python -m pat347.agg D [D ...]   (D = E1 M1 W ECL; files pat347/err/p347_{D}_{arm}_H{H}.npz, retrieval p347_{name}_retr)"""
import os
import sys

import numpy as np

HS = (96, 192, 336, 720)
NAME = {'E1': 'ETTh1', 'M1': 'ETTm1', 'W': 'weather', 'ECL': 'electricity', 'TRA': 'traffic'}
ARMS = [f'{m}_{p}' for m in ('res', 'dir') for p in ('rope', 'nope', 'path', 'lie')]


def load(D, arm):
    f = (lambda H: f'pat347/out/p347_{NAME[D]}_retr_H{H}.npz') if arm == 'retr' else (lambda H: f'pat347/err/p347_{D}_{arm}_H{H}.npz')
    if not all(os.path.exists(f(H)) for H in HS):
        return None
    return [np.load(f(H))['mse'] for H in HS]


def boot(a, b, n=300):
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(x), (n, len(x))) for x in a]
    A = np.mean([x[i].mean(1) for x, i in zip(a, idx)], 0)
    B = np.mean([x[i].mean(1) for x, i in zip(b, idx)], 0)
    r = 100 * (B - A) / A
    return 100 * (np.mean([x.mean() for x in b]) / np.mean([x.mean() for x in a]) - 1), np.percentile(r, 2.5), np.percentile(r, 97.5)


for D in sys.argv[1:]:
    e = {arm: load(D, arm) for arm in ['retr'] + ARMS}
    print(f'== {D} mean test MSE over H (per H)')
    for arm, v in e.items():
        if v is not None:
            print(f'  {arm:9s} {np.mean([x.mean() for x in v]):.4f}  ({" ".join(f"{x.mean():.4f}" for x in v)})')
    print('  paired: (B - A)/A %  [95% CI]   negative = B better')
    pairs = [('res_rope', 'res_path'), ('res_nope', 'res_path'), ('res_rope', 'res_lie'), ('res_nope', 'res_lie'),
             ('dir_rope', 'dir_path'), ('dir_nope', 'dir_path'), ('dir_rope', 'dir_lie'), ('dir_nope', 'dir_lie'),
             ('retr', 'res_rope'), ('dir_rope', 'res_rope')]
    for A, B in pairs:
        if e[A] is not None and e[B] is not None:
            d, lo, hi = boot(e[A], e[B])
            print(f'  {B:9s} vs {A:9s} {d:+6.2f}% [{lo:+.2f}, {hi:+.2f}]')
