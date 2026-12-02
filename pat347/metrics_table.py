"""PAT-347: MSE / MAE / MASE tables at H96 and H336 for Timer-XL (L672, rope, seed 2021), iTransformer+FreshCast (s3047),
FreshCast r and the direction-1 arms (per-channel, seed 2021). Metric definitions fixed before any MAE / MASE number was seen (2026-12-03):
  data: standardized with the training-split mean / std (as every method sees it).
  MAE  = mean over test origins x channels x steps of |error|.
  MASE = mean over origins and channels of MAE_{o,c} / s_c, s_c = in-sample seasonal-naive MAE of channel c on the training split,
         s_c = mean_t |x_t - x_{t-m}|, m = steps per day (ETTh/Traffic/Electricity 24, ETTm 96, Weather 144) (GIFT-Eval / Chronos style).
  Paired bootstrap over test origins (2000 resamples, seed 0), relative difference of the means.
usage: python pat347/metrics_table.py (needs numpy + pandas)"""
import os

import numpy as np
import pandas as pd

DATASETS = {'ETTh2': ('ETT-small/ETTh2.csv', 24, True), 'ETTm1': ('ETT-small/ETTm1.csv', 96, True),   # = fc_official.DATASETS
            'ETTm2': ('ETT-small/ETTm2.csv', 96, True), 'weather': ('weather/weather.csv', 144, False),
            'electricity': ('electricity/electricity.csv', 24, False), 'traffic': ('traffic/traffic.csv', 24, False)}

D = [('ETTm1', 'M1', 'M1'), ('weather', 'W', 'W'), ('traffic', 'T', 'TRA'), ('ETTh2', 'E', 'E2'), ('ETTm2', 'M2', 'M2'),
     ('electricity', 'EL', 'ECL')]
ARMS = ['r_vonly_rope', 'rx_full_rope', 'r_full_rope', 'r_full_path']
NAME = {'NAIVE': 'seasonal naive (test)', 'TXL': 'Timer-XL', 'FC': 'iTr+FC', 'r': 'FreshCast r', 'r_vonly_rope': 'V-only', 'rx_full_rope': '+X',
        'r_full_rope': 'D+RoPE', 'r_full_path': 'D+PaTH'}
rng = np.random.default_rng(0)


def series(ds):
    f, day, ett = DATASETS[ds]
    x = pd.read_csv(f'dataset/{f}').iloc[:, 1:].values.astype(np.float64)
    ntr = 12 * 30 * day if ett else int(len(x) * 0.7)
    return (x - x[:ntr].mean(0)) / x[:ntr].std(0), ntr, day


def scale(ds):
    x, ntr, day = series(ds)
    tr = x[:ntr]
    return np.abs(tr[day:] - tr[:-day]).mean(0)


def naive(ds, t, H):
    """actual seasonal naive at the same test origins: repeat the last observed day, yhat_{t+h} = x_{t - m + (h mod m)} (h = 0..H-1)."""
    x, _, m = series(ds)
    h = np.arange(H)
    se, ae = np.empty((len(t), x.shape[1])), np.empty((len(t), x.shape[1]))
    for i, ti in enumerate(t):
        e = x[ti - m + (h % m)] - x[ti + h]
        se[i], ae[i] = (e ** 2).mean(0), np.abs(e).mean(0)
    return se, ae


def ci(a, b, n=2000):
    i = rng.integers(0, len(a), (n, len(a)))
    lo, hi = np.percentile(a[i].mean(1) / b[i].mean(1) - 1, [2.5, 97.5])
    return f'{100 * (a.mean() / b.mean() - 1):+.2f}%' + ('' if lo > 0 or hi < 0 else ' ns')


for H in (96, 336):
    rows, cmp = {}, {}
    for ds, code, tx in D:
        s = scale(ds)
        z = np.load(f'pat347/top1/metrics/{ds}_H{H}.npz')
        t = z['t']
        po = {}                                                                     # method -> (mse_o, mae_o, mase_o) per origin
        nse, nae = naive(ds, t, H)
        po['NAIVE'] = (nse.mean(1), nae.mean(1), (nae / s).mean(1))
        f = f'pat347/err/p347_{tx}_dir_rope_H{H}.npz'
        if os.path.exists(f) and 'mae_c' in np.load(f).files:
            e = np.load(f); assert e['mae_c'].shape == (len(t), len(s)), (ds, e['mae_c'].shape)
            po['TXL'] = (e['mse'], e['mae'], (e['mae_c'] / s).mean(1))
        it = np.load(f'pat347/fc/eval_po/itr_{code}_H{H}_s3047_perorigin.npz')
        assert np.array_equal(it['t'], t)
        if 'fc_mae_c' in it.files:
            po['FC'] = (it['fc'], it['fc_mae_c'].mean(1), (it['fc_mae_c'] / s).mean(1))
        for k in ['r'] + ARMS:
            if f'mae_{k}' in z.files:
                po[k] = (z[f'mse_{k}'].mean(1), z[f'mae_{k}'].mean(1), (z[f'mae_{k}'] / s).mean(1))
        for k, v in po.items():
            rows.setdefault(NAME[k], {})[ds] = '{:.4f} / {:.4f} / {:.3f}'.format(*(a.mean() for a in v))
        for k in ('r_full_rope', 'r_full_path'):
            for ref in ('r', 'FC', 'TXL', 'NAIVE'):
                if k in po and ref in po:
                    cmp.setdefault(f'{NAME[k]} vs {NAME[ref]}', {})[ds] = ' | '.join(ci(po[k][j], po[ref][j]) for j in range(3))
    print(f'\n######## H{H}  cells: MSE / MAE / MASE')
    print(pd.DataFrame(rows).T.fillna('-').to_string())
    print(f'\n# H{H} relative difference, MSE | MAE | MASE (ns = 95% CI includes 0)')
    print(pd.DataFrame(cmp).T.fillna('-').to_string())
