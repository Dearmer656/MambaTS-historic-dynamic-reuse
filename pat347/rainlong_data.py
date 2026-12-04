"""PAT-347 multi-year rainfall task (2df9ba54 / 022db281): load + audit the raw Jena roof station files
(dataset/jena_raw/csv/mpi_roof_{2003b..2025}.csv, https://www.bgc-jena.mpg.de/wetter/data/).
build(): concatenates, parses 'Date Time' (dd.mm.yyyy HH:MM:SS, timestamp = end of the 10-min interval), sorts, drops exact
  duplicate rows, keeps the first of duplicated timestamps with differing values (counted), and stores the 9 channels used
  (rain, raining, p, T, Tdew, rh, wv, wd, + CO2/absent ignored) on a regular 10-min grid; missing grid rows = NaN.
audit(): per-year rows, missing grid rows, duplicates, sentinel (<= -999) counts per used channel, rain resolution (share of positive
  values on the 0.1 mm grid, smallest positive), wet-bin fraction, total mm, max 10-min rain, raining(s) range and rain/raining
  agreement, independent events (gap <= 6 dry bins) and those >= 1 mm.
usage: python pat347/rainlong_data.py   -> pat347/rainlong/grid.npz, pat347/rainlong/audit.json"""
import glob
import json
import os

import numpy as np
import pandas as pd

RAW = 'dataset/jena_raw/csv'
OUT = 'pat347/rainlong'
CH = ['rain (mm)', 'raining (s)', 'p (mbar)', 'T (degC)', 'Tdew (degC)', 'rh (%)', 'wv (m/s)', 'wd (deg)']


def events(rain, gap=6):
    wet = np.nan_to_num(rain) > 0
    idx = np.where(wet)[0]
    if not len(idx):
        return []
    br = np.where(np.diff(idx) > gap + 1)[0]
    st, en = np.r_[idx[0], idx[br + 1]], np.r_[idx[br], idx[-1]] + 1
    return [(a, b, float(np.nansum(rain[a:b]))) for a, b in zip(st, en)]


def build():
    fs = sorted(glob.glob(f'{RAW}/mpi_roof_*.csv'))
    dfs, info = [], {}
    for f in fs:
        d = pd.read_csv(f, encoding='latin-1')
        d.columns = [c.strip() for c in d.columns]
        assert all(c in d.columns for c in CH), (f, d.columns)
        info[os.path.basename(f)] = dict(rows=len(d), cols=len(d.columns))
        dfs.append(d[['Date Time'] + CH])
    df = pd.concat(dfs, ignore_index=True)
    df['t'] = pd.to_datetime(df['Date Time'], format='%d.%m.%Y %H:%M:%S')
    n0 = len(df)
    df = df.drop(columns='Date Time').drop_duplicates()
    n_exact = n0 - len(df)
    n_conflict = int(df['t'].duplicated().sum())
    df = df.sort_values('t', kind='stable').drop_duplicates('t', keep='first')
    off = df['t'].dt.minute % 10 != 0
    n_offgrid = int(off.sum())
    df = df[~off]
    grid = pd.date_range(df['t'].iloc[0], df['t'].iloc[-1], freq='10min')
    df = df.set_index('t').reindex(grid)
    X = df[CH].to_numpy(np.float64)
    meta = dict(files=info, exact_dup_rows=n_exact, conflicting_dup_timestamps=n_conflict, offgrid_rows=n_offgrid,
                grid=[str(grid[0]), str(grid[-1]), len(grid)])
    return grid, X, meta


def audit(grid, X, meta):
    yr = grid.year.to_numpy()
    out = dict(meta=meta, years={})
    for y in np.unique(yr):
        m = yr == y
        x = X[m]
        miss = np.isnan(x).all(1)
        rain, rs = x[:, 0], x[:, 1]
        ok = ~np.isnan(rain) & (rain > -999)
        pos = rain[ok & (rain > 0)]
        ev = events(np.where(ok, rain, 0))
        d = dict(grid_rows=int(m.sum()), missing_rows=int(miss.sum()),
                 sentinel={CH[c]: int((x[:, c] <= -999).sum()) for c in range(len(CH)) if (x[:, c] <= -999).any()},
                 nan_partial={CH[c]: int((np.isnan(x[:, c]) & ~miss).sum()) for c in range(len(CH)) if (np.isnan(x[:, c]) & ~miss).any()},
                 rain_neg=int((rain[ok] < 0).sum()), wet_frac=float((rain[ok] > 0).mean()), total_mm=float(rain[ok].sum()),
                 rain_max=float(rain[ok].max()), rain_min_pos=float(pos.min()) if len(pos) else None,
                 rain_on_0p1_grid=float(np.mean(np.abs(pos * 10 - np.round(pos * 10)) < 1e-6)) if len(pos) else None,
                 raining_max=float(np.nanmax(rs[rs > -999])) if (rs > -999).any() else None,
                 raining_pos_frac=float((rs[rs > -999] > 0).mean()),
                 rain_pos_raining0=int(((rain > 0) & (rs == 0)).sum()), rain0_raining_pos=int(((rain == 0) & (rs > 0)).sum()),
                 events=len(ev), events_ge1mm=int(sum(e[2] >= 1 for e in ev)))
        out['years'][int(y)] = d
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    grid, X, meta = build()
    a = audit(grid, X, meta)
    np.savez_compressed(f'{OUT}/grid.npz', t=grid.values.astype('datetime64[m]').astype(np.int64), X=X, ch=np.array(CH))
    json.dump(a, open(f'{OUT}/audit.json', 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(a['meta'], ensure_ascii=False)[:2000])
    print(f"{'year':>5} {'rows':>6} {'miss':>5} {'wet%':>5} {'mm':>6} {'max':>5} {'min+':>4} {'0.1g':>4} {'rsmax':>5} {'r+s0':>5} {'r0s+':>5} {'ev':>4} {'ev1':>4} sentinel")
    for y, d in a['years'].items():
        print(f"{y:>5} {d['grid_rows']:>6} {d['missing_rows']:>5} {d['wet_frac']*100:5.2f} {d['total_mm']:6.0f} {d['rain_max']:5.1f} "
              f"{d['rain_min_pos'] or 0:4.2f} {d['rain_on_0p1_grid'] or 0:4.2f} {d['raining_max'] or 0:5.0f} {d['rain_pos_raining0']:>5} "
              f"{d['rain0_raining_pos']:>5} {d['events']:>4} {d['events_ge1mm']:>4} {d['sentinel']} {d['nan_partial']}")


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
