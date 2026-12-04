"""PAT-347 rainfall task (08e93d0d) step 1: data audit of the local Weather CSV (dataset/weather/weather.csv).
Checks columns, units, timestamps, sentinels, rain semantics (interval vs cumulative), positive-amount distribution, and event
counts/durations per chronological split (Timer-XL Dataset_Custom: 70/10/20 by row count).
Event = maximal run of 10-min bins with rain > 0 (gaps of 0 dry bins; also reported with gap tolerance 1/3/6 bins, diagnostic).
usage: python pat347/rain_audit.py [OUT_JSON]"""
import json
import sys

import numpy as np
import pandas as pd

CSV = 'dataset/weather/weather.csv'


def runs(b):
    """start, length of runs of True in boolean array b."""
    d = np.diff(np.r_[0, b.astype(int), 0])
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return s, e - s


def events(rain, gap):
    """events allowing up to `gap` dry bins inside; returns list of (start, end_excl, total_mm)."""
    s, L = runs(rain > 0)
    ev = []
    for a, l in zip(s, L):
        if ev and a - ev[-1][1] <= gap:
            ev[-1][1] = a + l
        else:
            ev.append([a, a + l])
    return [(a, b, float(rain[a:b].sum())) for a, b in ev]


def main():
    out = {}
    df = pd.read_csv(CSV, encoding='latin-1')
    out['columns'] = list(df.columns)
    out['n_rows'] = len(df)
    t = pd.to_datetime(df['date'])
    dt = t.diff().dropna()
    out['dt_counts'] = {str(k): int(v) for k, v in dt.value_counts().head(8).items()}
    out['dup_timestamps'] = int(t.duplicated().sum())
    out['time_range'] = [str(t.iloc[0]), str(t.iloc[-1])]
    num = df.drop(columns='date')
    out['nan'] = {c: int(v) for c, v in num.isna().sum().items() if v}
    out['sentinel_le_-999'] = {c: int(v) for c, v in (num <= -999).sum().items() if v}
    out['col_min_max'] = {c: [float(num[c].min()), float(num[c].max())] for c in num.columns}
    rain, rs = df['rain (mm)'].to_numpy(float), df['raining (s)'].to_numpy(float)
    out['rain_negative'] = int((rain < 0).sum())
    out['rain_monotone_frac_nondecreasing'] = float((np.diff(rain) >= 0).mean())   # cumulative reading would be ~1
    pos = rain[rain > 0]
    vals, cnt = np.unique(np.round(pos, 3), return_counts=True)
    out['rain_pos_n'] = int(len(pos))
    out['rain_pos_quantiles'] = {q: float(np.quantile(pos, q)) for q in (0, .1, .25, .5, .75, .9, .99, 1)}
    out['rain_pos_top_values'] = [[float(v), int(c)] for v, c in sorted(zip(vals, cnt), key=lambda x: -x[1])[:12]]
    out['rain_resolution_gcd_guess'] = float(np.min(np.diff(np.unique(np.round(pos, 3))))) if len(vals) > 1 else None
    out['raining_s_range'] = [float(rs.min()), float(rs.max())]
    out['raining_s_top'] = [[float(v), int(c)] for v, c in zip(*np.unique(rs, return_counts=True))][:5]
    out['joint'] = {'rain>0 & raining>0': int(((rain > 0) & (rs > 0)).sum()), 'rain>0 & raining=0': int(((rain > 0) & (rs == 0)).sum()),
                    'rain=0 & raining>0': int(((rain == 0) & (rs > 0)).sum()), 'both 0': int(((rain == 0) & (rs == 0)).sum())}
    n = len(df)
    ntr, nte = int(n * 0.7), int(n * 0.2)
    sp = {'train': (0, ntr), 'val': (ntr, n - nte), 'test': (n - nte, n)}
    out['splits'] = {}
    for k, (a, b) in sp.items():
        r = rain[a:b]
        d = dict(rows=[a, b], time=[str(t.iloc[a]), str(t.iloc[b - 1])], wet_bin_frac=float((r > 0).mean()), total_mm=float(r.sum()))
        # next-hour accumulation target Y (6 bins), origins fully inside split
        Y = np.convolve(r, np.ones(6), 'valid')[1:]           # Y at origin i = sum r[i+1..i+6]
        d['Y_pos_frac'] = float((Y > 0).mean())
        d['Y_quantiles_pos'] = {q: float(np.quantile(Y[Y > 0], q)) for q in (.5, .9, .99)} if (Y > 0).any() else {}
        for gap in (0, 1, 3, 6):
            ev = events(r, gap)
            dur = np.array([e - s for s, e, _ in ev])
            amt = np.array([m for _, _, m in ev])
            d[f'events_gap{gap}'] = dict(n=len(ev), dur_bins_q={q: float(np.quantile(dur, q)) for q in (.5, .9, 1)} if len(ev) else {},
                                         mm_q={q: float(np.quantile(amt, q)) for q in (.5, .9, 1)} if len(ev) else {},
                                         n_ge_1mm=int((amt >= 1).sum()) if len(ev) else 0)
        out['splits'][k] = d
    js = json.dumps(out, indent=1, ensure_ascii=False)
    print(js)
    if len(sys.argv) > 1:
        open(sys.argv[1], 'w').write(js)


if __name__ == '__main__':
    main()
