"""PAT-317 FoX, report only: for Weather, mean f by hour-of-day (token start) for the most phase-dependent head per seed, and the
per-variable decay length (median over heads/layers). Uses pat_logs/p317fox_gates/fox_gates.json + the npz dumps."""
import json
import numpy as np
import pandas as pd
from pat317.fox_gates import test_border1
R = json.load(open('pat_logs/p317fox_gates/fox_gates.json'))
cols = pd.read_csv('dataset/weather/weather.csv', nrows=1).columns[1:]
dates = pd.to_datetime(pd.read_csv('dataset/weather/weather.csv', usecols=[0]).iloc[:, 0])
for cfg in 'ab':
    ellv = []
    for s in (2021, 2022, 2023):
        k = f'W_{cfg}_s{s}'
        r = R[k]
        z = np.load(f'pat_logs/p317fox_gates/p317_{k}_fox_ep10.npz' if False else f'pat_logs/p317fox_gates/p317_W_{cfg}_fox_s{s}_ep10.npz')
        lf, idx = z['logf'], z['idx']
        S, Lr, H, CN = lf.shape
        C, N, P = r['C'], r['N'], r['P']
        b1 = test_border1('W', int(z['seq_len']), len(dates))
        rows = b1 + idx[:, None] + P * np.arange(N)[None, :]
        hr = pd.DatetimeIndex(dates.values[rows.ravel()]).hour.values.reshape(S, N)
        best = max(r['heads'], key=lambda x: x['eta_ph'])
        y = np.exp(lf[:, best['layer'], best['head']].reshape(S, C, N))
        prof = [y.transpose(0, 2, 1)[hr == h].mean() for h in range(24)]
        print(f'W {cfg} s{s} head L{best["layer"]}H{best["head"]} eta_ph {best["eta_ph"]:.3f}: mean f by hour 0..23 =',
              ' '.join(f'{v:.2f}' for v in prof))
        ellv.append(np.median(np.array([h['ell_var'] for h in r['heads']]), 0))
    m = np.mean(ellv, 0)
    order = np.argsort(m)
    print(f'W {cfg} per-variable decay length (tokens, median over heads, mean of seeds), short -> long:')
    print('   ' + '; '.join(f'{cols[i]} {m[i]:.2f}' for i in order))
