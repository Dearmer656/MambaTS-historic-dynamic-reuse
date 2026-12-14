"""PAT-317 FoX gate analysis from pat_logs/p317fox_gates/p317_{D}_{cfg}_fox_s{seed}_ep{EP}.npz (dumped at the H96 test run).
Per (dataset, config, seed, layer, head), over all dumped (test sample, variable, token) entries of log f:
  ell_tok  = -1 / mean(log f)        decay length in tokens (FoX bias over d tokens ~ -d/ell); ell_time = ell_tok * token span
  eta_var  = between-variable variance / total variance of log f
  eta_ph   = between-phase variance of the variable-demeaned log f / total variance
             phase = day-of-week of the token start (ETTh: token span is a multiple of 24 h, so hour-of-day is constant)
                   = hour-of-day of the token start (Weather, 10-min data)
  eta_pos  = between-token-position variance of the variable-demeaned log f / total variance (report only)
Usage: python -m pat317.fox_gates [--ep 10] [--json out.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DS = {'E1': ('ETT-small', 'ETTh1.csv', 'h'), 'E2': ('ETT-small', 'ETTh2.csv', 'h'), 'W': ('weather', 'weather.csv', '10min')}
CFGS, SEEDS = ('a', 'b'), (2021, 2022, 2023)
NTOK = {'a': 7, 'b': 28}


def test_border1(D, seq_len, n_rows):
    if D in ('E1', 'E2'):
        return 12 * 30 * 24 + 4 * 30 * 24 - seq_len
    num_train, num_test = int(n_rows * 0.7), int(n_rows * 0.2)
    return n_rows - num_test - seq_len


def eta(y, g):
    """between-group variance of y by integer labels g, divided by var(y) (population)."""
    tot = y.var()
    if tot <= 0:
        return 0.0
    cnt = np.bincount(g)
    mu = np.bincount(g, y) / np.maximum(cnt, 1)
    return float((cnt * (mu - y.mean()) ** 2).sum() / len(y) / tot)


def analyse(D, cfg, f):
    z = np.load(f)
    logf, idx = z['logf'], z['idx']                                  # S, layers, H, C*N
    C, P, sl = int(z['n_vars']), int(z['input_token_len']), int(z['seq_len'])
    S, Lr, H, CN = logf.shape
    N = CN // C
    sub, fn, unit = DS[D]
    dates = pd.to_datetime(pd.read_csv(f'dataset/{sub}/{fn}').iloc[:, 0])
    b1 = test_border1(D, sl, len(dates))
    rows = b1 + idx[:, None] + P * np.arange(N)[None, :]             # S, N token start rows
    ts = dates.values[rows]
    ph = (pd.DatetimeIndex(ts.ravel()).dayofweek if unit == 'h' else pd.DatetimeIndex(ts.ravel()).hour).values.reshape(S, N)
    span_h = P * (1.0 if unit == 'h' else 1 / 6)
    lf = logf.reshape(S, Lr, H, C, N)
    var_lab = np.broadcast_to(np.arange(C)[None, :, None], (S, C, N)).ravel()
    ph_lab = np.broadcast_to(ph[:, None, :], (S, C, N)).ravel()
    pos_lab = np.broadcast_to(np.arange(N)[None, None, :], (S, C, N)).ravel()
    out = []
    for l in range(Lr):
        for h in range(H):
            y = lf[:, l, h].astype(np.float64).ravel()
            vm = np.bincount(var_lab, y) / np.bincount(var_lab)
            yd = y - vm[var_lab]                                     # variable-demeaned
            tot = y.var()
            m = y.mean()
            ell = float(-1 / m) if m < 0 else float('inf')
            out.append(dict(layer=l, head=h, mean_f=float(np.exp(y).mean()), ell_tok=ell, ell_hours=ell * span_h,
                            eta_var=eta(y, var_lab),
                            eta_ph=float(eta(yd, ph_lab) * yd.var() / tot) if tot > 0 else 0.0,
                            eta_pos=float(eta(yd, pos_lab) * yd.var() / tot) if tot > 0 else 0.0,
                            ell_var=[float(-1 / v) if v < 0 else float('inf') for v in vm]))
    return dict(S=S, C=C, N=N, P=P, span_h=span_h, heads=out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ep', type=int, default=10)
    p.add_argument('--json', default='pat_logs/p317fox_gates/fox_gates.json')
    a = p.parse_args()
    R = {}
    for D in DS:
        for cfg in CFGS:
            for s in SEEDS:
                f = Path(f'pat_logs/p317fox_gates/p317_{D}_{cfg}_fox_s{s}_ep{a.ep}.npz')
                if not f.exists():
                    continue
                r = analyse(D, cfg, f)
                R[f'{D}_{cfg}_s{s}'] = r
                hs = r['heads']
                q = lambda k: np.median([x[k] for x in hs])
                mx = lambda k: max(x[k] for x in hs)
                print(f'{D} {cfg} s{s} S={r["S"]} N={r["N"]} | ell_tok med {q("ell_tok"):.2f} [{min(x["ell_tok"] for x in hs):.2f},'
                      f' {mx("ell_tok"):.2f}] ({q("ell_hours"):.0f} h) mean_f {q("mean_f"):.3f} | eta_var med {q("eta_var"):.3f} max {mx("eta_var"):.3f}'
                      f' | eta_ph med {q("eta_ph"):.3f} max {mx("eta_ph"):.3f} | eta_pos med {q("eta_pos"):.3f} max {mx("eta_pos"):.3f}')
    json.dump(R, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
