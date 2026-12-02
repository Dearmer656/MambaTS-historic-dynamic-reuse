"""PAT-347: frequency-domain comparison of ETTh1 / ETTm1 / Weather / Traffic (training segment, every channel standardised).
Welch PSD, Hann window of 28 days (resolution 1/28 cycles per day), 50% overlap, mean removed per segment.
Power shares in [1/28, 12] cycles/day (12 = Nyquist of the hourly datasets, so all four are compared on the same band):
  daily  = bins at k cycles/day (k = 1..12) +-1 bin
  weekly = bins at k + j/7 cycles/day around the daily lines (k >= 1), +-1 bin: weekly modulation of the daily profile
  slow   = periods longer than ~1.1 days (bins 1..25): multi-day swings, the weekly cycle itself, trend
  rest   = everything else (broadband, non-periodic)
Also: normalised spectral entropy over the band (1 = white noise).
usage: python pat347/fft_compare.py OUT_DIR"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
DS = [('ETTh1', 'dataset/ETT-small/ETTh1.csv', 24), ('ETTm1', 'dataset/ETT-small/ETTm1.csv', 96),
      ('Weather', 'dataset/weather/weather.csv', 144), ('Traffic', 'dataset/traffic/traffic.csv', 24),
      ('ETTh2', 'dataset/ETT-small/ETTh2.csv', 24), ('ETTm2', 'dataset/ETT-small/ETTm2.csv', 96),
      ('Electricity', 'dataset/electricity/electricity.csv', 24)]
NB = 12 * 28                                                            # bins 0..NB cover [0, 12] cycles/day
idx = np.arange(NB + 1)


def near(mask_centres):
    m = np.zeros(NB + 1, bool)
    for c in mask_centres:
        for d in (-1, 0, 1):
            if 1 <= c + d <= NB:
                m[c + d] = True
    return m


daily = near(range(28, NB + 1, 28))
weekly = near([c for c in range(28, NB + 1, 4) if c % 28]) & ~daily & (idx >= 26)   # sidebands k +- j/7 around the daily lines
slow = (idx >= 1) & (idx <= 25)                                         # periods longer than ~1.1 days (multi-day / weekly / trend)
band = idx >= 1
rest = band & ~daily & ~weekly & ~slow
res, spec = {}, {}
for name, csv, P in DS:
    df = pd.read_csv(csv)
    X = df.drop(columns='date').values.astype(np.float64)
    n_tr = 12 * 30 * P if name.startswith('ETT') else int(len(X) * 0.7)
    X = X[:n_tr]
    X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-8)
    f, S = welch(X, fs=P, window='hann', nperseg=28 * P, noverlap=14 * P, detrend='constant', axis=0)   # f in cycles/day
    S = S[:NB + 1].T                                                    # C x (NB+1), bins at k/28 cycles/day
    assert np.allclose(f[:NB + 1], idx / 28)
    tot = S[:, band].sum(1)
    sh = {k: S[:, m].sum(1) / tot for k, m in (('daily', daily), ('daily_sideband', weekly), ('slow', slow), ('rest', rest))}
    p = S[:, band] / tot[:, None]
    sh['entropy'] = -(p * np.log(p + 1e-30)).sum(1) / np.log(band.sum())
    res[name] = sh
    spec[name] = S / tot[:, None]
    q = {k: np.percentile(v, [25, 50, 75]) for k, v in sh.items()}
    print(f'{name:8s} C {X.shape[1]:4d} | ' + ' | '.join(f'{k} {q[k][1]:.3f} [{q[k][0]:.3f}, {q[k][2]:.3f}]' for k in sh), flush=True)

np.savez(f'{out}/fft_shares.npz', **{f'{n}_{k}': v for n, d in res.items() for k, v in d.items()})
col = {'ETTh1': '#1f77b4', 'ETTm1': '#2ca02c', 'Weather': '#ff7f0e', 'Traffic': '#d62728', 'ETTh2': '#9467bd', 'ETTm2': '#8c564b', 'Electricity': '#e377c2'}
fig, ax = plt.subplots(1, 3, figsize=(19, 5), gridspec_kw=dict(width_ratios=[2.2, 1, 1.2]))
fr = idx[1:] / 28
for n, S in spec.items():
    q = np.percentile(S[:, 1:], [25, 50, 75], 0)
    ax[0].fill_between(fr, q[0], q[2], color=col[n], alpha=0.15)
    ax[0].plot(fr, q[1], color=col[n], lw=1.2, label=f'{n} (median over {S.shape[0]} channels)')
ax[0].set_xscale('log'); ax[0].set_yscale('log')
for x, l in ((1 / 7, '1/week'), (1, '1/day'), (2, '2/day'), (3, '3/day')):
    ax[0].axvline(x, c='gray', ls=':', lw=0.8); ax[0].text(x, ax[0].get_ylim()[1] * 0.5, l, fontsize=8, ha='center')
ax[0].set_xlabel('frequency (cycles per day)'); ax[0].set_ylabel('PSD share per bin (total band power = 1)')
ax[0].set_title('Welch PSD, training segment, standardised channels (band 1/28 .. 12 per day)')
ax[0].legend(fontsize=8)
names = list(res)
bot = np.zeros(len(names))
for k, c in (('daily', '#4c72b0'), ('daily_sideband', '#55a868'), ('slow', '#c44e52'), ('rest', '#8c8c8c')):
    v = np.array([np.median(res[n][k]) for n in names])
    ax[1].bar(names, v, bottom=bot, color=c, label=k, width=0.6)
    for i, (b, h) in enumerate(zip(bot, v)):
        if h > 0.04:
            ax[1].text(i, b + h / 2, f'{h:.2f}', ha='center', va='center', fontsize=8, color='white')
    bot += v
ax[1].set_title('Median power share per channel\n(bars: medians, so may not sum to 1)', fontsize=10); ax[1].legend(fontsize=8)
for n in names:
    ax[2].scatter(res[n]['daily'], res[n]['slow'], s=8 if n == 'Traffic' else 30, alpha=0.5 if n == 'Traffic' else 0.9,
                  color=col[n], label=n)
ax[2].set_xlabel('daily share'); ax[2].set_ylabel('slow share (period > 1.1 day)'); ax[2].set_title('Per channel'); ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(f'{out}/fft_compare.png', dpi=110)
print('saved', out)
