"""PAT-347 rainfall task (comment 08e93d0d): does ORDERED older rainfall/meteorological history add next-hour rain skill beyond the
recent hour, an order-free summary of the same older window, and the same older rows shuffled?  Registered before any result.

Data: dataset/weather/weather.csv (Jena 2020, 10-min). Audit (pat347/rain_audit.py -> pat347/rain/audit.json): `rain (mm)` is an
  interval amount (tipping resolution 0.1 mm, no negatives, no sentinels); one exact duplicate row (2020-05-12 06:00) is dropped; one
  1h40 gap (2020-05-29 09:30 -> 11:10): origins whose window crosses it are excluded; sentinel -9999 in `wv` (1 row): origins whose
  window touches it are excluded. Splits = Timer-XL Dataset_Custom 70/10/20 by row (computed after dropping the duplicate).
Origin t (row index; row t = interval ending at its timestamp, completed at the origin): inputs rows t-35..t (L=36, 6 h), recent =
  t-5..t (W=6), older = t-35..t-6 (30 rows); target Y6 = sum rain[t+1..t+6] (mm, next hour), secondary Y18 = sum rain[t+1..t+18].
  Origin kept iff rows t-35..t+18 lie inside one split, contain no gap and no sentinel (same origin set for every arm, both horizons).
  Wet = rain > 0 (= >= 0.1 mm, the gauge resolution).
Settings: `rain` = channels rain, raining(s); `multi` = + p, T, Tdew, rh, wv, sin(wd), cos(wd).
Arms:
  zero; persist (Y6 = past-hour rain sum; Y18 = 3x); clim (train mean of Y);
  recent   : rows t-5..t, flattened;
  ordered  : rows t-35..t, flattened;
  shuffled : as ordered, older 30 rows permuted jointly across channels (rng((seed, t)), fixed per origin); recent rows untouched;
  summary  : recent + per channel min/max/mean/std over the older 30 rows + wet fraction of rain and of raining(s) over them.
Learned arms: MLP in->64->64->1, ReLU, dropout 0.1, AdamW lr 1e-3 wd 1e-4, batch 256, 50 epochs; inputs standardised with train
  statistics (no per-window normalisation); epoch chosen on an inner validation = last 10% of the TRAIN origins (the val split is
  used only for the gate); regression on Y (MSE loss, output clipped at 0); separate occurrence classifier, same recipe, BCE on
  I(Y>0), epoch by inner-val Brier. Seeds 0, 1, 2; per-origin squared error averaged over seeds.
Metrics: MSE (mm^2, primary), MAE, Brier and PR-AUC (classifier). Slices by past bins only: dry (past hour no rain) / wet; wet split
  into started (no rain in t-11..t-6) / continuing. Y-based slices (onset, cessation, heavy) diagnostic only.
CI: paired moving-block bootstrap over origins in time order, 2000 resamples; block = smallest lag at which the TRAIN ACF of Y6 < 0.05,
  rounded up to a multiple of 6, at least 36. Statistic: MSE_a / MSE_b - 1.
Gate (per setting, val, H=6): ordered vs recent <= -3% with CI upper < 0, AND ordered vs shuffled CI upper < 0, AND ordered vs summary
  CI upper < 0. Locked test only for a setting that passes. H=18 is reported, not gated.
usage: python pat347/rain_screen.py OUT_DIR [SPLIT=val]"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

CSV = 'dataset/weather/weather.csv'
L, W, HS = 36, 6, (6, 18)
SEEDS = (0, 1, 2)
ARMS = ('recent', 'ordered', 'shuffled', 'summary')
EPOCHS, BS = 50, 256


def load():
    df = pd.read_csv(CSV, encoding='latin-1')
    t = pd.to_datetime(df['date'])
    keep = ~(t.duplicated() & df.drop(columns='date').duplicated())
    assert (~keep).sum() == 1
    df, t = df[keep].reset_index(drop=True), t[keep].reset_index(drop=True)
    cols = list(df.columns)
    get = lambda pre: df[[c for c in cols if c.startswith(pre)][0]].to_numpy(float)
    wd = np.deg2rad(get('wd '))
    X = np.stack([get('rain'), get('raining'), get('p '), get('T '), get('Tdew'), get('rh'), get('wv '), np.sin(wd), np.cos(wd)], 1)
    bad = (X <= -999).any(1)
    step_ok = np.r_[True, (t.diff().iloc[1:] == pd.Timedelta('10min')).to_numpy()]   # row i continuous with i-1
    return X, bad, step_ok, t


def origins(X, bad, step_ok):
    n = len(X)
    ntr, nte = int(n * 0.7), int(n * 0.2)
    sp = {'train': (0, ntr), 'val': (ntr, n - nte), 'test': (n - nte, n)}
    cb = np.cumsum(bad); cg = np.cumsum(~step_ok)
    out = {}
    for k, (a, b) in sp.items():
        o = []
        for t in range(a + L - 1, b - max(HS)):
            lo, hi = t - L + 1, t + max(HS)
            if cb[hi] - (cb[lo - 1] if lo else 0) == 0 and cg[hi] - cg[lo] == 0:
                o.append(t)
        out[k] = np.array(o)
    return out


def targets(rain, o, H):
    c = np.r_[0, np.cumsum(rain)]
    return c[o + H + 1] - c[o + 1]


def feats(X, o, arm, setting, seed):
    ch = [0, 1] if setting == 'rain' else list(range(X.shape[1]))
    idx = o[:, None] + np.arange(-L + 1, 1)[None]                 # (N, 36)
    Z = X[idx][:, :, ch]                                          # (N, 36, C)
    rec, old = Z[:, -W:], Z[:, :-W]
    if arm == 'recent':
        return rec.reshape(len(o), -1)
    if arm == 'ordered':
        return Z.reshape(len(o), -1)
    if arm == 'shuffled':
        old = old.copy()
        for i, t in enumerate(o):
            old[i] = old[i][np.random.default_rng((seed, int(t))).permutation(L - W)]
        return np.concatenate([old, rec], 1).reshape(len(o), -1)
    s = [old.min(1), old.max(1), old.mean(1), old.std(1), (old[:, :, :2] > 0).mean(1)]
    return np.concatenate([rec.reshape(len(o), -1)] + s, 1)


class MLP(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(s, x):
        return s.f(x).squeeze(-1)


def fit(Xtr, ytr, Xev, seed, cls):
    """train on the first 90% of train origins, pick the epoch on the last 10% (inner val); returns predictions on Xev."""
    torch.manual_seed(seed)
    n = len(Xtr); ni = int(0.9 * n)
    mu, sd = Xtr[:ni].mean(0), Xtr[:ni].std(0) + 1e-6
    f = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32)
    xa, ya, xi, yi, xe = f(Xtr[:ni]), torch.tensor(ytr[:ni], dtype=torch.float32), f(Xtr[ni:]), ytr[ni:], f(Xev)
    m = MLP(xa.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss() if cls else nn.MSELoss()
    g = torch.Generator().manual_seed(seed)
    best, state = np.inf, None
    out = (lambda z: torch.sigmoid(z)) if cls else (lambda z: z.clamp(min=0))
    for ep in range(EPOCHS):
        m.train()
        for b in torch.randperm(ni, generator=g).split(BS):
            opt.zero_grad(); lossf(m(xa[b]), ya[b]).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            p = out(m(xi)).numpy()
        sc = np.mean((p - yi) ** 2)                                # MSE (reg) or Brier (cls) on inner val
        if sc < best:
            best, state = sc, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        return out(m(xe)).numpy()


def block_len(y):
    y = y - y.mean()
    v = (y * y).mean()
    for k in range(1, 2000):
        if (y[:-k] * y[k:]).mean() / v < 0.05:
            return max(36, int(np.ceil(k / 6) * 6))
    return 2000


def boot(se_a, se_b, B, nb=2000, seed=0):
    n = len(se_a)
    rng = np.random.default_rng(seed)
    nblk = int(np.ceil(n / B))
    st = rng.integers(0, n - B + 1, size=(nb, nblk))
    idx = (st[:, :, None] + np.arange(B)[None, None]).reshape(nb, -1)[:, :n]
    r = se_a[idx].mean(1) / se_b[idx].mean(1) - 1
    return float(se_a.mean() / se_b.mean() - 1), float(np.quantile(r, .025)), float(np.quantile(r, .975))


def pr_auc(p, y):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p)) if y.any() else float('nan')


def main():
    od = sys.argv[1]
    SPLIT = sys.argv[2] if len(sys.argv) > 2 else 'val'
    os.makedirs(od, exist_ok=True)
    torch.set_num_threads(4)
    X, bad, step_ok, ts = load()
    O = origins(X, bad, step_ok)
    rain = X[:, 0]
    B = block_len(targets(rain, O['train'], 6))
    ot, oe = O['train'], O[SPLIT]
    past1 = targets(rain, oe - W, W)                               # rain in t-5..t
    prev1 = targets(rain, oe - 2 * W, W)                           # rain in t-11..t-6
    sl = {'all': np.ones(len(oe), bool), 'dry': past1 == 0, 'wet': past1 > 0, 'started': (past1 > 0) & (prev1 == 0),
          'continuing': (past1 > 0) & (prev1 > 0)}
    res = dict(split=SPLIT, n_origins={k: len(v) for k, v in O.items()}, block=B, slices_n={k: int(v.sum()) for k, v in sl.items()})
    print(f'origins {res["n_origins"]} block {B} slices {res["slices_n"]}', flush=True)
    save = {'origin': oe}
    t0 = time.time()
    for H in HS:
        ytr, ye = targets(rain, ot, H), targets(rain, oe, H)
        save[f'y{H}'] = ye
        res[f'H{H}'] = {'Y_pos': int((ye > 0).sum()), 'slices_pos': {k: int((ye[v] > 0).sum()) for k, v in sl.items()}}
        preds = {'zero': np.zeros_like(ye), 'persist': past1 * (H / W), 'clim': np.full_like(ye, ytr.mean())}
        probs = {}
        for setting in ('rain', 'multi'):
            for arm in ARMS:
                Ftr = feats(X, ot, arm, setting, 0) if arm != 'shuffled' else None
                P, C = [], []
                for s in SEEDS:
                    if arm == 'shuffled':
                        Ftr = feats(X, ot, arm, setting, s)
                    Fe = feats(X, oe, arm, setting, s)
                    P.append(fit(Ftr, ytr, Fe, s, False))
                    C.append(fit(Ftr, (ytr > 0).astype(np.float32), Fe, s, True))
                key = f'{setting}:{arm}'
                preds[key], probs[key] = np.stack(P), np.stack(C)
                print(f'  H{H} {key} done ({time.time() - t0:.0f}s)', flush=True)
        r = {}
        for k, p in preds.items():
            se = ((p - ye) ** 2).mean(0) if p.ndim == 2 else (p - ye) ** 2
            ae = np.abs(p - ye).mean(0) if p.ndim == 2 else np.abs(p - ye)
            r[k] = {'mse': {n_: float(se[m].mean()) for n_, m in sl.items()}, 'mae': float(ae.mean())}
            if k in probs:
                pc = probs[k]
                r[k]['brier'] = float(((pc - (ye > 0)) ** 2).mean(0).mean())
                r[k]['pr_auc_seeds'] = [pr_auc(q, ye > 0) for q in pc]
            save[f'H{H}_{k}'] = p
            if k in probs:
                save[f'H{H}_{k}_prob'] = probs[k]
        res[f'H{H}']['arms'] = r
        cmp = {}
        for setting in ('rain', 'multi'):
            se = {a: ((preds[f'{setting}:{a}'] - ye) ** 2).mean(0) for a in ARMS}
            for a, b in (('ordered', 'recent'), ('ordered', 'shuffled'), ('ordered', 'summary'), ('summary', 'recent'),
                         ('shuffled', 'recent'), ('recent', 'zero'), ('recent', 'persist')):
                sb = se[b] if b in se else (preds[b] - ye) ** 2
                cmp[f'{setting}:{a}-{b}'] = {n_: boot(se[a][m], sb[m], B) if m.sum() > B else None for n_, m in sl.items()}
            if H == 6:
                c = cmp
                g = (c[f'{setting}:ordered-recent']['all'][0] <= -0.03 and c[f'{setting}:ordered-recent']['all'][2] < 0
                     and c[f'{setting}:ordered-shuffled']['all'][2] < 0 and c[f'{setting}:ordered-summary']['all'][2] < 0)
                res.setdefault('gate', {})[setting] = bool(g)
        res[f'H{H}']['cmp'] = cmp
    np.savez_compressed(f'{od}/preds_{SPLIT}.npz', **save)
    json.dump(res, open(f'{od}/res_{SPLIT}.json', 'w'), indent=1)
    print(json.dumps(res.get('gate')), flush=True)


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
