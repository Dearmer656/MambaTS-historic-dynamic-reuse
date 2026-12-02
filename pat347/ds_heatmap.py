"""PAT-347 use-case look: day x time-of-day heatmaps of every channel, for comparing how non-stationary the datasets are.
Raw panel: channel standardised on the training segment.  z panel: causal baseline = median of the same time of day over the previous
7 days, z = (x - baseline) / MAD of that residual per (time of day, channel).  Same rule for every dataset.
Also prints per-channel shock statistics (fraction of steps with |z| > 6).
usage: python pat347/ds_heatmap.py NAME CSV STEPS_PER_DAY TRAIN_FRAC OUT_DIR"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

name, csv, P, frac, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
os.makedirs(out, exist_ok=True)
df = pd.read_csv(csv)
dates = pd.to_datetime(df['date'])
cols = [c for c in df.columns if c != 'date']
X = df[cols].values.astype(np.float64)
T, C = X.shape
if name.startswith('ETT'):                                             # Timer-XL / Informer ETT borders (12/4/4 months)
    m = P * 30
    n_tr, b_te = 12 * m, 16 * m
else:
    n_tr, b_te = int(T * frac), T - int(T * 0.2)
X = (X - X[:n_tr].mean(0)) / X[:n_tr].std(0)
lag = np.stack([np.r_[np.full((P * k, C), np.nan), X[:-P * k]] for k in range(1, 8)])
base = np.nanmedian(lag, 0)
res = X - base
tod = np.arange(T) % P
sc = np.stack([np.nanmedian(np.abs(res[tod == h]), 0) * 1.4826 for h in range(P)])
z = np.nan_to_num(res / np.maximum(sc[tod], 1e-3))
frac6 = (np.abs(z) > 6).mean(0)
print(f'{name}: T {T} C {C} steps/day {P} | |z|>6 fraction per channel: median {np.median(frac6):.4f}, max {frac6.max():.4f} | '
      f'overall |z| p99 {np.percentile(np.abs(z), 99):.1f}')
D = T // P
ncol = min(C, 7)
pages = [list(range(i, min(i + ncol, C))) for i in range(0, C, ncol)]
for pi, chs in enumerate(pages):
    fig, ax = plt.subplots(2, ncol, figsize=(2.7 * ncol, 10), sharey=True, squeeze=False)
    for k in range(ncol):
        if k >= len(chs):
            ax[0, k].axis('off'); ax[1, k].axis('off'); continue
        c = chs[k]
        raw = X[:D * P, c].reshape(D, P)
        lo, hi = np.percentile(raw, [0.5, 99.5])
        ax[0, k].imshow(raw, aspect='auto', cmap='viridis', vmin=lo, vmax=hi, interpolation='nearest')
        ax[1, k].imshow(np.clip(z[:D * P, c].reshape(D, P), -10, 10), aspect='auto', cmap='RdBu_r', vmin=-10, vmax=10, interpolation='nearest')
        ax[0, k].set_title(f'{cols[c][:18]}', fontsize=9)
        ax[1, k].set_title(f'z  (|z|>6: {frac6[c]:.2%})', fontsize=9)
        for a in ax[:, k]:
            for b in (n_tr, b_te):
                a.axhline(b / P, color='k', lw=0.8, ls='--')
            a.set_xticks([0, P // 4, P // 2, 3 * P // 4]); a.set_xticklabels(['0h', '6h', '12h', '18h'], fontsize=8)
    yt = np.arange(0, D, max(1, D // 8))
    for a in ax[:, 0]:
        a.set_yticks(yt); a.set_yticklabels([dates.iloc[int(d) * P].strftime('%Y-%m-%d') for d in yt], fontsize=7)
    fig.suptitle(f'{name}: day x time-of-day. Top: standardised value. Bottom: z vs median of same time, previous 7 days '
                 f'(colour clipped ±10). Dashed: val / test start', fontsize=10)
    fig.tight_layout()
    fig.savefig(f'{out}/{name}_p{pi + 1}.png', dpi=100)
np.save(f'{out}/{name}_frac6.npy', frac6)
print('saved', out)
