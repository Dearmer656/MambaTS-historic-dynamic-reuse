"""PAT-347 multi-year rainfall retrieval (task 2df9ba54, protocol decisions 022db281). Registered before any result.

Data: pat347/rainlong/grid.npz from pat347/rainlong_data.py (Jena roof station, 2003-11-24 .. 2025, regular 10-min grid; timestamp =
  end of the interval). Audit (pat347/rainlong/audit.json): rain gauge 0.1 mm resolution in every year; `raining (s)` changes
  behaviour around 2011 (rows with raining>0 & rain=0: 4.7k-10.2k per year 2004-2010 vs 1.6k-3.8k from 2011) -> raining(s) is NOT
  used as a feature (only reported for the dry-but-raining diagnostic); a 548-row outage in 2007 and other sentinel/missing rows
  make every window touching them invalid.
Features per row (8): rain, p, T, Tdew, rh, wv, sin(wd), cos(wd); standardised by fit-year (2004-2015) row mean/std.
Splits by calendar year of the origin: fit 2004-2015 (MLP baselines only), inner val 2016 (temperature selection), val 2017-2019
  (gates), test 2021-2024 (locked, not run here). 2020 (and 2003b/2025) only ever appear as retrieval candidates.
Origin t: query rows t-35..t (6 h) and target rows t+1..t+36 all valid and in the same split. Y6 = sum rain[t+1..t+6] (primary),
  Y36 = sum rain[t+1..t+36] (supplementary). R = last 6 query rows, O = previous 30.
Candidate s (any year): rows s-35..s+36 valid; usable for origin t iff s + 36 <= t (continuations of both targets known) and
  s > t - RANGE. Banks RANGE = 30 d, 365 d, 1826 d (5y), 3652 d (10y) of calendar time (grid rows; missing time is not compressed).
  An origin whose 30d bank has < K = 100 usable candidates is dropped from ALL comparisons (counted).
Pool: per origin and bank, the K = 100 candidates with smallest d_R^2 (mean squared standardised difference over R, 6x8).
  Prediction = softmax-weighted mean of the candidates' Y6 / Y36; occurrence probability = weighted mean of 1[Y_c > 0].
Arms (score on the SAME pool, logits = tau * score / sbar_arm, sbar_arm = median over inner-val origins of the within-pool std of
  score with the 10y bank; tau from {0.25, 0.5, 0.75, 1, 2, 4}, chosen per arm by inner-val Y6 MSE with the 10y bank):
  recent   : -d_R^2
  ordered  : -(d_R^2 + 5 d_O^2) / 6   (full 6 h time-aligned Euclidean; NOT called PaTH)
  shuffled : as ordered, but O of the query and of every candidate permuted independently (all channels together), permutation =
             argsort of splitmix64(seed, window end row, role in {query, candidate}, position); seeds 0, 1, 2; squared errors
             averaged over seeds for the gate, per-seed numbers reported.
  summary  : -(d_R^2 + 5 d_S^2) / 6, S = per-channel min/max/mean/std over O + wet fraction of rain over O (33 dims, standardised
             by fit-origin statistics); d_S^2 = mean squared difference.
  trend    : as summary with S + [bins since the last wet row in the 36-row query (36 if none), no-wet flag, p[t] - p[t-35]].
Stage 1 (bank size): recent arm, tau locked on 10y; primary gate 10y vs 30d: Y6 MSE <= -3% and CI upper < 0 (val, all origins);
  1y, 5y reported. Stage 2 (fixed 10y bank, run regardless of Stage 1): wet slice g_t = 1[rain[t] > 0] (last completed bin):
  ordered vs recent <= -3% with CI upper < 0 AND ordered beats shuffled, summary and trend with CI upper < 0. Dry and all origins
  reported; G_wet - G_dry CI from the same joint block resample.
Baselines (reported): zero; persist (past-hour sum, x6 for Y36); clim (fit mean of Y by month x hour); MLP recent (R) and MLP full
  (36 rows): in->64->64->1, dropout 0.1, AdamW 1e-3/1e-4, batch 1024, 20 epochs, epoch by 2016 MSE, seeds 0-2, fit origins.
Slices (past only): wet/dry (g_t); past hour wet/dry; started/continuing; past 24 h dry/wet; dry with raining(s) > 0 at t.
CI: block bootstrap over non-overlapping calendar blocks of B rows (B = max(144, first lag where the fit ACF of Y6 < 0.05, rounded up
  to a multiple of 6)); 2000 resamples; statistic MSE_a / MSE_b - 1 on the resampled origins.
Diagnostics: share of top-K (and of softmax weight) from the last 24 h; nearest d_R^2; pool size; per-event SSE shares.
usage: python pat347/rainlong_retr.py OUT_DIR [SPLIT=val]   (test refused unless RAINLONG_TEST=1)"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

QL, RW, H6, H36, K = 36, 6, 6, 36, 100
DAY = 144
BANKS = {'30d': 30 * DAY, '1y': 365 * DAY, '5y': 1826 * DAY, '10y': 3652 * DAY}
TAUS = (0.25, 0.5, 0.75, 1.0, 2.0, 4.0)
ARMS = ('recent', 'ordered', 'shuffled', 'summary', 'trend')
SPLITS = {'fit': range(2004, 2016), 'inner': (2016,), 'val': (2017, 2018, 2019), 'test': (2021, 2022, 2023, 2024)}
SEEDS = (0, 1, 2)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def load():
    d = np.load('pat347/rainlong/grid.npz')
    t = d['t'].astype('datetime64[m]')
    X = d['X']
    raw = X[:, [0, 2, 3, 4, 5, 6, 7]]                              # rain p T Tdew rh wv wd
    valid = ~(np.isnan(raw).any(1) | (raw <= -999).any(1))
    wd = np.deg2rad(np.nan_to_num(X[:, 7]))
    F = np.stack([X[:, 0], X[:, 2], X[:, 3], X[:, 4], X[:, 5], X[:, 6], np.sin(wd), np.cos(wd)], 1)
    F[~valid] = 0.0
    raining = np.where(np.isnan(X[:, 1]) | (X[:, 1] <= -999), 0.0, X[:, 1])
    year = t.astype('datetime64[Y]').astype(int) + 1970
    return t, F, valid, raining, year


def window_ok(valid):
    """ok[s] iff rows s-35 .. s+36 are all valid."""
    c = np.r_[0, np.cumsum(~valid)]
    n = len(valid)
    s = np.arange(n)
    lo, hi = s - QL + 1, s + H36
    ok = (lo >= 0) & (hi < n)
    ok[ok] = (c[hi[ok] + 1] - c[lo[ok]]) == 0
    return ok


def origins_of(split, ok, year):
    ys = SPLITS[split]
    n = len(ok)
    s = np.arange(n)
    inyr = np.isin(year, ys)
    same = np.zeros(n, bool)
    m = (s - QL + 1 >= 0) & (s + H36 < n)
    same[m] = inyr[s[m] - QL + 1] & inyr[s[m] + H36] & inyr[s[m]]
    return np.where(ok & same)[0]


def ysum(rain, o, H):
    c = np.r_[0, np.cumsum(rain)]
    return c[o + H + 1] - c[o + 1]


def splitmix(x):
    x = (x + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return x ^ (x >> np.uint64(31))


def perms(seed, ends, role):
    """(len(ends), 30) permutation of the O rows for windows ending at `ends`, role 0 = query, 1 = candidate."""
    with np.errstate(over='ignore'):
        key = (np.uint64(seed) * np.uint64(1000003) + np.uint64(role)) * np.uint64(10 ** 9 + 7)
        x = key + ends.astype(np.uint64)[:, None] * np.uint64(64) + np.arange(QL - RW, dtype=np.uint64)[None]
        return np.argsort(splitmix(x), axis=1, kind='stable')


def rows(Fz, ends, a, b):
    """stack rows ends+a .. ends+b (inclusive offsets) -> (n, b-a+1, C)."""
    return Fz[ends[:, None] + np.arange(a, b + 1)[None]]


def summ(Fz, rain, ends):
    O = rows(Fz, ends, -QL + 1, -RW)
    wet = (rain[ends[:, None] + np.arange(-QL + 1, -RW + 1)[None]] > 0).mean(1, keepdims=True)
    return np.concatenate([O.min(1), O.max(1), O.mean(1), O.std(1), wet], 1)


def trendf(F, rain, ends):
    w = rain[ends[:, None] + np.arange(-QL + 1, 1)[None]] > 0          # (n, 36), last col = t
    any_ = w.any(1)
    since = np.where(any_, np.argmax(w[:, ::-1], 1), QL).astype(float)
    dp = F[ends, 1] - F[ends - QL + 1, 1]
    return np.stack([since, (~any_).astype(float), dp], 1)


def retrieve(Fz, cand, origins, banks):
    """exact top-K by d_R^2 for each bank; returns {bank: (idx into cand (n,K) int64, d (n,K))}, n_avail per bank."""
    Rc = torch.tensor(rows(Fz, cand, -RW + 1, 0).reshape(len(cand), -1), dtype=torch.float32, device=DEV)
    nc = (Rc ** 2).sum(1)
    ct = torch.tensor(cand, device=DEV)
    out = {b: [np.zeros((len(origins), K), np.int64), np.zeros((len(origins), K), np.float32)] for b in banks}
    avail = {b: np.zeros(len(origins), np.int64) for b in banks}
    rmax = max(BANKS[b] for b in banks)
    CH = 256
    for i in range(0, len(origins), CH):
        o = origins[i:i + CH]
        lo = np.searchsorted(cand, o.min() - rmax + 1)
        hi = np.searchsorted(cand, o.max() - H36, side='right')
        Rq = torch.tensor(rows(Fz, o, -RW + 1, 0).reshape(len(o), -1), dtype=torch.float32, device=DEV)
        D = ((Rq ** 2).sum(1, keepdim=True) + nc[None, lo:hi] - 2 * Rq @ Rc[lo:hi].T).clamp(min=0) / Rq.shape[1]
        s = ct[None, lo:hi]
        ot = torch.tensor(o, device=DEV)[:, None]
        causal = s + H36 <= ot
        for b in banks:
            m = causal & (s > ot - BANKS[b])
            avail[b][i:i + len(o)] = m.sum(1).cpu().numpy()
            Db = D.masked_fill(~m, float('inf'))
            v, j = torch.topk(Db, K, dim=1, largest=False)
            out[b][0][i:i + len(o)] = (j + lo).cpu().numpy()
            out[b][1][i:i + len(o)] = v.cpu().numpy()
    return out, avail


def scores(arm, Fz, rain, F, o, cj, seed, stats, ch=2000):
    """score (n, K) for origins o and candidate ends cj (n, K); chunked over origins."""
    if len(o) > ch:
        return np.concatenate([scores(arm, Fz, rain, F, o[i:i + ch], cj[i:i + ch], seed, stats, ch) for i in range(0, len(o), ch)])
    n = len(o)
    flat = cj.reshape(-1)
    Rq, Rc = rows(Fz, o, -RW + 1, 0), rows(Fz, flat, -RW + 1, 0).reshape(n, K, RW, -1)
    dR = ((Rq[:, None] - Rc) ** 2).mean((2, 3))
    if arm == 'recent':
        return -dR
    if arm in ('ordered', 'shuffled'):
        Oq, Oc = rows(Fz, o, -QL + 1, -RW), rows(Fz, flat, -QL + 1, -RW)
        if arm == 'shuffled':
            Oq = np.take_along_axis(Oq, perms(seed, o, 0)[:, :, None], 1)
            Oc = np.take_along_axis(Oc, perms(seed, flat, 1)[:, :, None], 1)
        Oc = Oc.reshape(n, K, QL - RW, -1)
        dO = ((Oq[:, None] - Oc) ** 2).mean((2, 3))
        return -(dR + 5 * dO) / 6
    Sq, Sc = summ(Fz, rain, o), summ(Fz, rain, flat)
    if arm == 'trend':
        Sq, Sc = np.c_[Sq, trendf(F, rain, o)], np.c_[Sc, trendf(F, rain, flat)]
    mu, sd = stats[arm]
    Sq, Sc = (Sq - mu) / sd, ((Sc - mu) / sd).reshape(n, K, -1)
    dS = ((Sq[:, None] - Sc) ** 2).mean(2)
    return -(dR + 5 * dS) / 6


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class MLP(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(s, x):
        return s.f(x).squeeze(-1)


def mlp(Xtr, ytr, Xin, yin, Xev, seed, epochs=20, bs=1024):
    torch.manual_seed(seed)
    f = lambda a: torch.tensor(a, dtype=torch.float32, device=DEV)
    xa, ya, xi, xe = f(Xtr), f(ytr), f(Xin), f(Xev)
    m = MLP(xa.shape[1]).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    g = torch.Generator(device='cpu').manual_seed(seed)
    best, state = np.inf, None
    for _ in range(epochs):
        m.train()
        for b in torch.randperm(len(xa), generator=g).split(bs):
            b = b.to(DEV)
            opt.zero_grad(); nn.functional.mse_loss(m(xa[b]), ya[b]).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            sc = float(((m(xi).clamp(min=0).cpu().numpy() - yin) ** 2).mean())
        if sc < best:
            best, state = sc, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        return m(xe).clamp(min=0).cpu().numpy()


def block_len(y):
    y = y - y.mean(); v = (y * y).mean()
    for k in range(1, 5000):
        if (y[:-k] * y[k:]).mean() / v < 0.05:
            return max(DAY, int(np.ceil(k / 6) * 6))
    return 5000


def boot_pairs(se, pairs, blk, nb=2000, seed=0):
    """se: {name: (n,) squared errors}; pairs: list of (a, b, mask); returns {(a,b,slice): (est, lo, hi)} with one joint resample."""
    ub, inv = np.unique(blk, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ub), size=(nb, len(ub)))
    cnt = np.stack([np.bincount(d, minlength=len(ub)) for d in draws])          # (nb, nblocks) multiplicity
    out = {}
    sums = {}
    for a, b, name, m in pairs:
        for k in (a, b):
            if (k, name) not in sums:
                s = np.bincount(inv[m], se[k][m], minlength=len(ub))
                sums[(k, name)] = s
        if (name, 'n') not in sums:
            sums[(name, 'n')] = np.bincount(inv[m], minlength=len(ub)).astype(float)
        ra = cnt @ sums[(a, name)]; rb = cnt @ sums[(b, name)]
        r = ra / rb - 1
        out[(a, b, name)] = (float(se[a][m].mean() / se[b][m].mean() - 1), r)
    return out


def main():
    od = sys.argv[1]
    SPLIT = sys.argv[2] if len(sys.argv) > 2 else 'val'
    assert SPLIT != 'test' or os.environ.get('RAINLONG_TEST') == '1', 'locked test not opened'
    os.makedirs(od, exist_ok=True)
    t0 = time.time()
    tt, F, valid, raining, year = load()
    rain = F[:, 0].copy()
    ok = window_ok(valid)
    fitrows = np.isin(year, SPLITS['fit']) & valid
    mu, sd = F[fitrows].mean(0), F[fitrows].std(0)
    Fz = (F - mu) / sd
    Fz[~valid] = 0.0
    cand = np.where(ok)[0]
    O = {k: origins_of(k, ok, year) for k in ('fit', 'inner', SPLIT)}
    res = dict(split=SPLIT, n_cand=len(cand), n_origins_raw={k: len(v) for k, v in O.items()})
    print(f'cand {len(cand)} origins {res["n_origins_raw"]} ({time.time() - t0:.0f}s)', flush=True)
    # summary / trend standardisation from fit origins
    so = O['fit']
    stats = {}
    S = summ(Fz, rain, so); stats['summary'] = (S.mean(0), S.std(0) + 1e-6)
    S2 = np.c_[S, trendf(F, rain, so)]; stats['trend'] = (S2.mean(0), S2.std(0) + 1e-6)
    # retrieval for inner (10y only) and eval split (all banks)
    ri, ai = retrieve(Fz, cand, O['inner'], ['10y'])
    re, ae = retrieve(Fz, cand, O[SPLIT], list(BANKS))
    keep_i = ai['10y'] >= K
    keep_e = ae['30d'] >= K
    res['dropped_lt_K'] = {'inner': int((~keep_i).sum()), SPLIT: int((~keep_e).sum())}
    oi = O['inner'][keep_i]; ri = {b: (v[0][keep_i], v[1][keep_i]) for b, v in ri.items()}
    oe = O[SPLIT][keep_e]; re = {b: (v[0][keep_e], v[1][keep_e]) for b, v in re.items()}
    res['n_eval'] = len(oe)
    res['avail_min'] = {b: int(ae[b][keep_e].min()) for b in BANKS}
    print(f'retrieval done ({time.time() - t0:.0f}s) dropped {res["dropped_lt_K"]}', flush=True)
    ycand6, ycand36 = ysum(rain, cand, H6), ysum(rain, cand, H36)
    yi6 = ysum(rain, oi, H6)
    ye = {6: ysum(rain, oe, H6), 36: ysum(rain, oe, H36)}
    # sbar + tau on inner val (10y)
    sel = {}
    for arm in ARMS:
        seeds = SEEDS if arm == 'shuffled' else (0,)
        sc = [scores(arm, Fz, rain, F, oi, cand[ri['10y'][0]], s, stats) for s in seeds]
        sbar = float(np.median(np.concatenate([x.std(1) for x in sc])))
        mse = []
        for tau in TAUS:
            p = np.mean([(softmax(tau * x / sbar) * ycand6[ri['10y'][0]]).sum(1) for x in sc], 0) if arm != 'shuffled' else None
            if arm == 'shuffled':
                se = np.mean([((softmax(tau * x / sbar) * ycand6[ri['10y'][0]]).sum(1) - yi6) ** 2 for x in sc], 0)
            else:
                se = (p - yi6) ** 2
            mse.append(float(se.mean()))
        sel[arm] = dict(sbar=sbar, tau=TAUS[int(np.argmin(mse))], inner_mse=dict(zip(map(str, TAUS), mse)))
        print(f'  inner {arm}: sbar {sbar:.4g} tau {sel[arm]["tau"]} ({time.time() - t0:.0f}s)', flush=True)
    res['selected'] = sel
    # eval predictions: one weight matrix per (arm, seed), used for both horizons
    P = {6: {}, 36: {}}; PP = {}; se = {}
    yc = {6: ycand6, 36: ycand36}

    def put(key, ws, idx):
        for H in (6, 36):
            pr = [(w * yc[H][idx]).sum(1) for w in ws]
            P[H][key] = np.stack(pr) if len(ws) > 1 else pr[0]
            PP[(H, key)] = np.mean([(w * (yc[H][idx] > 0)).sum(1) for w in ws], 0)

    for b in BANKS:                                                  # Stage 1: recent arm, every bank
        idx = re[b][0]
        put(f'bank{b}:recent', [softmax(sel['recent']['tau'] * scores('recent', Fz, rain, F, oe, cand[idx], 0, stats) / sel['recent']['sbar'])], idx)
    idx = re['10y'][0]
    for arm in ARMS:                                                 # Stage 2: same 10y pool
        if arm == 'recent':
            continue
        seeds = SEEDS if arm == 'shuffled' else (0,)
        put(f'10y:{arm}', [softmax(sel[arm]['tau'] * scores(arm, Fz, rain, F, oe, cand[idx], s, stats) / sel[arm]['sbar']) for s in seeds], idx)
        print(f'  eval {arm} done ({time.time() - t0:.0f}s)', flush=True)
    past1 = ysum(rain, oe - RW, RW)
    fo = O['fit']
    key = lambda o: (tt[o].astype('datetime64[M]').astype(int) % 12) * 24 + (tt[o].astype('datetime64[h]').astype(int) % 24)
    for H in (6, 36):
        P[H]['10y:recent'] = P[H]['bank10y:recent']
        PP[(H, '10y:recent')] = PP[(H, 'bank10y:recent')]
        P[H]['zero'] = np.zeros(len(oe))
        P[H]['persist'] = past1 * (H / RW)
        yf = ysum(rain, fo, H)
        cl = np.bincount(key(fo), yf, minlength=288) / np.maximum(np.bincount(key(fo), minlength=288), 1)
        P[H]['clim'] = cl[key(oe)]
    # MLP baselines (Y6 only, reported)
    yf6, yin6 = ysum(rain, O['fit'], H6), ysum(rain, O['inner'], H6)
    for nm, (a, b) in (('mlp_recent', (-RW + 1, 0)), ('mlp_full', (-QL + 1, 0))):
        f = lambda o: rows(Fz, o, a, b).reshape(len(o), -1)
        P[6][nm] = np.stack([mlp(f(O['fit']), yf6, f(O['inner']), yin6, f(oe), s) for s in SEEDS])
        print(f'  {nm} done ({time.time() - t0:.0f}s)', flush=True)
    # slices
    g = rain[oe] > 0
    p1 = ysum(rain, oe - RW, RW) > 0
    p2 = ysum(rain, oe - 2 * RW, RW) > 0
    c = np.r_[0, np.cumsum(rain > 0)]
    lo24 = np.maximum(oe - DAY + 1, 0)
    w24 = (c[oe + 1] - c[lo24]) > 0
    sl = {'all': np.ones(len(oe), bool), 'wet': g, 'dry': ~g, 'hour_wet': p1, 'hour_dry': ~p1, 'started': p1 & ~p2,
          'continuing': p1 & p2, '24h_wet': w24, '24h_dry': ~w24, 'dry_raining_s': (~g) & (raining[oe] > 0)}
    res['slices_n'] = {k: int(v.sum()) for k, v in sl.items()}
    res['slices_ypos6'] = {k: int((ye[6][v] > 0).sum()) for k, v in sl.items()}
    B = block_len(ysum(rain, O['fit'], H6))
    blk = (oe - oe.min()) // B
    res['block'] = B
    # metrics
    from sklearn.metrics import average_precision_score
    for H in (6, 36):
        se[H] = {k: (((v - ye[H]) ** 2).mean(0) if v.ndim == 2 else (v - ye[H]) ** 2) for k, v in P[H].items()}
        m = {}
        for k, v in P[H].items():
            m[k] = {'mse': {n: float(se[H][k][s].mean()) for n, s in sl.items()},
                    'mae': float((np.abs(v - ye[H]).mean(0) if v.ndim == 2 else np.abs(v - ye[H])).mean())}
            if v.ndim == 2:
                m[k]['mse_per_seed'] = [float(((x - ye[H]) ** 2).mean()) for x in v]
            if (H, k) in PP:
                pb = PP[(H, k)]
                m[k]['brier'] = float(((pb - (ye[H] > 0)) ** 2).mean())
                m[k]['pr_auc'] = float(average_precision_score(ye[H] > 0, pb))
        res[f'H{H}'] = m
        pairs = []
        for nm in ('all', 'wet', 'dry', 'started', 'continuing', '24h_dry', '24h_wet'):
            for a, b in (('bank10y:recent', 'bank30d:recent'), ('bank1y:recent', 'bank30d:recent'), ('bank5y:recent', 'bank30d:recent'),
                         ('10y:ordered', '10y:recent'), ('10y:ordered', '10y:shuffled'), ('10y:ordered', '10y:summary'),
                         ('10y:ordered', '10y:trend'), ('10y:summary', '10y:recent'), ('10y:trend', '10y:recent'),
                         ('10y:shuffled', '10y:recent'), ('10y:recent', 'zero'), ('10y:recent', 'persist'), ('10y:recent', 'clim')) + \
                    ((('10y:recent', 'mlp_recent'), ('10y:recent', 'mlp_full'), ('mlp_full', 'mlp_recent')) if H == 6 else ()):
                pairs.append((a, b, nm, sl[nm]))
        bo = boot_pairs(se[H], pairs, blk)
        cmp = {}
        for (a, b, nm), (est, r) in bo.items():
            cmp[f'{a} - {b} | {nm}'] = (est, float(np.quantile(r, .025)), float(np.quantile(r, .975)))
        # wet-dry gain difference, ordered vs recent
        if H == 6:
            rw = bo[('10y:ordered', '10y:recent', 'wet')][1]; rd = bo[('10y:ordered', '10y:recent', 'dry')][1]
            ew = bo[('10y:ordered', '10y:recent', 'wet')][0]; ed = bo[('10y:ordered', '10y:recent', 'dry')][0]
            cmp['G_wet - G_dry (ordered vs recent)'] = (ew - ed, float(np.quantile(rw - rd, .025)), float(np.quantile(rw - rd, .975)))
        res[f'H{H}_cmp'] = cmp
    c6 = res['H6_cmp']
    s1 = c6['bank10y:recent - bank30d:recent | all']
    s2 = [c6[f'10y:ordered - 10y:{b} | wet'] for b in ('recent', 'shuffled', 'summary', 'trend')]
    res['gate'] = {'stage1': bool(s1[0] <= -0.03 and s1[2] < 0),
                   'stage2': bool(s2[0][0] <= -0.03 and all(x[2] < 0 for x in s2))}
    # diagnostics on the 10y recent pool
    idx = re['10y'][0]
    lag = oe[:, None] - cand[idx]
    w = softmax(sel['recent']['tau'] * -re['10y'][1].astype(np.float64) / sel['recent']['sbar'])
    res['diag'] = {'topK_from_24h': float((lag <= DAY).mean()), 'weight_from_24h': float((w * (lag <= DAY)).sum(1).mean()),
                   'nn_dR2_median': {b: float(np.median(re[b][1][:, 0])) for b in BANKS},
                   'lag_quantiles_days': {q: float(np.quantile(lag, q) / DAY) for q in (.1, .5, .9)}}
    np.savez_compressed(f'{od}/preds_{SPLIT}.npz', origin=oe, y6=ye[6], y36=ye[36], **{f'H{H}|{k}': v for H in P for k, v in P[H].items()},
                        **{f'prob|H{H}|{k}': v for (H, k), v in PP.items()}, pool10y=cand[re['10y'][0]].astype(np.int64))
    json.dump(res, open(f'{od}/res_{SPLIT}.json', 'w'), indent=1)
    print(json.dumps(res['gate']), f'({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
