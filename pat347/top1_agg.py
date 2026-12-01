"""PAT-347 step 1 aggregation (ETTm1, H = 96). Per-origin test MSE; paired bootstrap (2000, seed 0) over test origins of (B - A)/A %.
G1: full beats A (V directly) and B (vonly), both CIs < 0.  G2: shuffled-D full worse than full, CI > 0.  usage: python -m pat347.top1_agg POS"""
import sys

import numpy as np


def boot(a, b, n=2000):
    i = np.random.default_rng(0).integers(0, len(a), (n, len(a)))
    r = 100 * (b[i].mean(1) / a[i].mean(1) - 1)
    return 100 * (b.mean() / a.mean() - 1), np.percentile(r, 2.5), np.percentile(r, 97.5)


pos = sys.argv[1]
f, v = np.load(f'pat347/top1/out/full_{pos}.npz'), np.load(f'pat347/top1/out/vonly_{pos}.npz')
e = {'A (V direct)': f['A'], 'FreshCast r (ref)': f['r'], 'B vonly': v['model'], 'C full': f['model'], 'C shuffled D': f['shuf']}
for k, x in e.items():
    print(f'{k:18s} {x.mean():.5f}')
for a, b in (('A (V direct)', 'C full'), ('B vonly', 'C full'), ('C full', 'C shuffled D'), ('FreshCast r (ref)', 'C full')):
    d, lo, hi = boot(e[a], e[b])
    print(f'{b} vs {a}: {d:+.2f}% [{lo:+.2f}, {hi:+.2f}]')
