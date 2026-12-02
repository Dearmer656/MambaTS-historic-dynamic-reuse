"""PAT-347 P0 report: split x lead decomposition table, val-shrinkage test result, curves, and the per-sample decomposition behind
'MSE gain > MAE gain' (gain by decile of the retrieval error of each (origin, channel) cell, test).
usage: python pat347/p0_report.py  (numpy, matplotlib)"""
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from boot import fmt, rel  # noqa: E402  (run from pat347/ on sys.path)

DS = ['ETTm1', 'weather', 'traffic', 'ETTh2', 'ETTm2', 'electricity']
SEG = {96: [(0, 32), (32, 64), (64, 96)], 336: [(0, 96), (96, 192), (192, 288), (288, 336)]}
print('| dataset | H | arm | split | MSE r | MSE yhat | 2E[ec] | E[c^2] | Delta | kappa |')
print('|---|---|---|---|---|---|---|---|---|---|')
for H in (96, 336):
    for ds in DS:
        for tag in ('r_full_rope', 'rx_full_rope'):
            f = f'pat347/p0/{ds}_H{H}_{tag}.npz'
            if not os.path.exists(f):
                continue
            z = np.load(f)
            for sp in ('train', 'val', 'test'):
                n = z[f'{sp}_n'] * 1.0
                ee, cc, ec = (z[f'{sp}_{k}'] for k in ('ee', 'cc', 'ec'))
                mr, al, en = ee.sum() / n / H, 2 * ec.sum() / n / H, cc.sum() / n / H
                print(f'| {ds} | {H} | {tag} | {sp} | {mr:.4f} | {mr - al + en:.4f} | {al:.4f} | {en:.4f} | {al - en:+.4f} | {ec.sum() / cc.sum():.3f} |')
print('\n| dataset | H | arm | lambda* (val) | test MSE r | yhat | shrink | shrink vs yhat | shrink vs r | test kappa by lead segment |')
print('|---|---|---|---|---|---|---|---|---|---|')
for H in (96, 336):
    for ds in DS:
        for tag in ('r_full_rope', 'r_full_path', 'rx_full_rope', 'r_vonly_rope'):
            f = f'pat347/p0/{ds}_H{H}_{tag}.npz'
            if not os.path.exists(f):
                continue
            z = np.load(f)
            r, m, s = z['test_po_r'], z['test_po_model'], z['test_po_shrink']
            seg = ' / '.join(f'{z["test_ec"][a:b].sum() / z["test_cc"][a:b].sum():.2f}' for a, b in SEG[H])
            print(f'| {ds} | {H} | {tag} | {float(z["lam"]):.3f} | {r.mean():.4f} | {m.mean():.4f} | {s.mean():.4f} | {fmt(rel(s, m, H))} | '
                  f'{fmt(rel(s, r, H))} | {seg} |')
# curves
for H in (96, 336):
    fig, ax = plt.subplots(2, 6, figsize=(24, 7), sharex=True)
    for i, ds in enumerate(DS):
        f = f'pat347/p0/{ds}_H{H}_r_full_rope.npz'
        if not os.path.exists(f):
            continue
        z = np.load(f)
        for sp, ls in (('train', ':'), ('val', '--'), ('test', '-')):
            n = z[f'{sp}_n'] * 1.0
            ax[0, i].plot(2 * z[f'{sp}_ec'] / n, 'C0' + ls, label=f'2E[ec] {sp}')
            ax[0, i].plot(z[f'{sp}_cc'] / n, 'C1' + ls, label=f'E[c^2] {sp}')
            ax[1, i].plot((2 * z[f'{sp}_ec'] - z[f'{sp}_cc']) / (z[f'{sp}_ee']), 'C2' + ls, label=f'Delta_h / E[e_h^2] {sp}')
        ax[0, i].set_title(f'{ds} H{H} (D+RoPE)'); ax[1, i].axhline(0, color='k', lw=0.5); ax[1, i].set_xlabel('lead h')
    ax[0, 0].legend(fontsize=7); ax[1, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f'pat347/p0/curves_H{H}.png', dpi=90)
# MSE vs MAE: gain by decile of the retrieval error (test cells)
print('\n| dataset | H | decile of r cell MSE (1 = smallest) -> D+RoPE MSE gain vs r (%) | share of total MSE reduction in top decile |')
print('|---|---|---|---|')
for H in (96, 336):
    for ds in DS:
        f = f'pat347/top1/metrics/{ds}_H{H}.npz'
        if not os.path.exists(f):
            continue
        z = np.load(f)
        er, em = z['mse_r'].ravel(), z['mse_r_full_rope'].ravel()
        q = np.quantile(er, np.linspace(0, 1, 11))
        b = np.clip(np.searchsorted(q, er, side='right') - 1, 0, 9)
        g = [100 * (1 - em[b == k].sum() / er[b == k].sum()) for k in range(10)]
        red = [(er[b == k] - em[b == k]).sum() for k in range(10)]
        print(f'| {ds} | {H} | {" ".join(f"{x:+.1f}" for x in g)} | {red[9] / sum(red):.2f} |')
