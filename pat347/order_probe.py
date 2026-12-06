"""PAT-347 order probe (registered before any result): is the null "ordered = shuffled" in the multi-year rainfall task because
(1) the methods cannot use order, or (2) the forecast does not need order?

Data / features / splits: as pat347/rainlong_retr.py (Jena 2003-2025 10-min grid, 8 features standardised on fit rows; fit 2004-2015,
  inner 2016 (epoch / tau selection), val 2017-2019 (all decisions); test 2021-2024 NOT used).
Windows L in {36, 144, 432} rows (6 h, 24 h, 72 h). R = last 6 rows, O = the L-6 rows before R. ONE origin set for every window,
  arm and model: origin t valid iff rows t-431 .. t+36 are all valid and all in the same split.
Targets. Real: Y6 = rain over t+1..t+6 (primary), Y36 = t+1..t+36 (reported). Positive controls (deterministic functions of O of the
  window under test, order-dependent, invisible to an order-free summary of O; standardised by fit-origin mean/std):
  C1 = mean standardised p over the second half of O - mean over the first half (n_O//2 rows first half).
  C2 = rain centroid in O: sum_i (i/(n_O-1)) r_i / sum_i r_i - 0.5 (i = 0 oldest), 0 if no rain in O; scored on origins with rain in O.
Arms: ordered (R+O in time order); shuffled (O rows permuted, all channels together, independently per sample: fresh permutation per
  sample per batch in training, fixed generator 10007+seed at eval; R untouched; separate model); recent (R only, real targets);
  summary (MLP only, real targets: [R flat, per-channel min/max/mean/std of O + wet fraction of O]).
Families (fixed, no tuning): mlp (flat -> 256 -> 256, ReLU, dropout 0.1); gru (2 layers, hidden 128, last state); tf (linear 8->64 +
  learned positional embedding, 2 pre-norm encoder layers, 4 heads, ff 128, dropout 0.1, last token). Head: linear -> 2 outputs.
  AdamW 1e-3 / 1e-4, batch 1024, 10 epochs, epoch with best inner MSE (real: Y6; control: C1+C2). Real-target loss
  = MSE(Y6)/var_fit(Y6) + MSE(Y36)/var_fit(Y36); predictions of Y clamped >= 0 at eval. Real: seeds 0,1,2; controls: seed 0.
Aligned retrieval (the Stage 2 method, 6 h only): 10y bank, pool of K=100 by d_R^2, ordered vs shuffled scores of rainlong_retr
  (shuffled seed 0), value = candidate's own C1 / C2, tau from {0.25..4} per arm and control by inner MSE.
Step 1 (can the method use order?), per family x window (+ retrieval at 6 h): on val, ordered vs shuffled MSE ratio - 1 <= -20% with
  95% CI upper < 0 for BOTH C1 (all origins) and C2 (origins with rain in O)  -> PASS.
Step 2 (does Y6 need order?), PASS cells only, 3-seed mean squared errors, slices all and wet (rain[t] > 0):
  order effect = ordered/shuffled - 1, CI Bonferroni-adjusted over (#PASS cells x 2 slices), 10000 block resamples.
  Reason 1 (order info exists, earlier method was the limit): some cell/slice with effect <= -3% and adjusted CI upper < 0.
  Reason 2 (order not needed at these windows): every PASS cell/slice has adjusted CI lower > -3%.
  Otherwise inconclusive (report CI widths). No PASS cell -> no conclusion from Step 2.
CI: calendar blocks of B rows (rainlong_retr.block_len on fit Y6), joint resample.
usage: python pat347/order_probe.py {mlp|gru|tf|retr} [OUT=pat347/orderprobe]"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rainlong_retr as RR  # noqa: E402

LS = (36, 144, 432)
LMAX, RW, H6, H36 = 432, 6, 6, 36
EPOCHS, BS = 10, 1024
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def origins(split, valid, year):
    c = np.r_[0, np.cumsum(~valid)]
    n = len(valid)
    s = np.arange(n)
    lo, hi = s - LMAX + 1, s + H36
    ok = (lo >= 0) & (hi < n)
    inyr = np.isin(year, RR.SPLITS[split])
    ok[ok] = ((c[hi[ok] + 1] - c[lo[ok]]) == 0) & inyr[lo[ok]] & inyr[hi[ok]] & inyr[s[ok]]
    return np.where(ok)[0]


def controls(Fz, rain, L):
    """C1, C2 as full-length arrays indexed by window end t (valid where t-L+1 >= 0)."""
    n = len(rain)
    nO = L - RW
    h = nO // 2
    t = np.arange(n)
    a = t - L + 1                                   # first O row
    cp = np.r_[0, np.cumsum(Fz[:, 1].astype(np.float64))]
    cr = np.r_[0, np.cumsum(rain.astype(np.float64))]
    cjr = np.r_[0, np.cumsum(np.arange(n, dtype=np.float64) * rain)]
    C1 = np.zeros(n); C2 = np.zeros(n); has = np.zeros(n, bool)
    m = a >= 0
    am = a[m]
    e = am + nO                                     # exclusive end of O
    C1[m] = (cp[e] - cp[am + h]) / (nO - h) - (cp[am + h] - cp[am]) / h
    S = cr[e] - cr[am]
    J = cjr[e] - cjr[am] - am * S                   # sum (j - a) r_j
    pos = S > 1e-9
    v = np.zeros(len(am)); v[pos] = J[pos] / (S[pos] * (nO - 1)) - 0.5
    C2[m] = v; has[m] = pos
    return C1, C2, has


def summary_feats(W, rainW):
    """W (B, nO, 8) standardised O rows, rainW (B, nO) raw rain -> (B, 33)."""
    return torch.cat([W.min(1).values, W.max(1).values, W.mean(1), W.std(1, unbiased=False), (rainW > 0).float().mean(1, keepdim=True)], 1)


class MLPm(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 2))

    def forward(s, x):
        return s.f(x.flatten(1))


class GRUm(nn.Module):
    def __init__(s, L):
        super().__init__()
        s.g = nn.GRU(8, 128, num_layers=2, batch_first=True)
        s.h = nn.Linear(128, 2)

    def forward(s, x):
        return s.h(s.g(x)[0][:, -1])


class TFm(nn.Module):
    def __init__(s, L):
        super().__init__()
        s.e = nn.Linear(8, 64)
        s.pos = nn.Parameter(torch.randn(L, 64) * 0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(64, 4, 128, 0.1, batch_first=True, norm_first=True), 2)
        s.n = nn.LayerNorm(64)
        s.h = nn.Linear(64, 2)

    def forward(s, x):
        return s.h(s.n(s.enc(s.e(x) + s.pos[None, :x.shape[1]]))[:, -1])


class Data:
    def __init__(s):
        tt, F, valid, raining, year = RR.load()
        s.rain = F[:, 0].copy()
        fitrows = np.isin(year, RR.SPLITS['fit']) & valid
        mu, sd = F[fitrows].mean(0), F[fitrows].std(0)
        s.Fz = ((F - mu) / sd).astype(np.float32); s.Fz[~valid] = 0
        s.valid, s.year = valid, year
        s.O = {k: origins(k, valid, year) for k in ('fit', 'inner', 'val')}
        s.Y = {k: np.stack([RR.ysum(s.rain, o, H6), RR.ysum(s.rain, o, H36)], 1).astype(np.float32) for k, o in s.O.items()}
        s.yvar = s.Y['fit'].var(0)
        s.C, s.has = {}, {}
        for L in LS:
            C1, C2, has = controls(s.Fz, s.rain, L)
            st = np.stack([C1, C2], 1)
            f = st[s.O['fit']]
            mu_c, sd_c = f.mean(0), f.std(0)
            s.C[L] = {k: ((st[o] - mu_c) / sd_c).astype(np.float32) for k, o in s.O.items()}
            s.has[L] = {k: has[o] for k, o in s.O.items()}
        s.Fz_t = torch.tensor(s.Fz, device=DEV)
        s.rain_t = torch.tensor(s.rain, dtype=torch.float32, device=DEV)


def window(D, o_t, L):
    idx = o_t[:, None] + torch.arange(-L + 1, 1, device=DEV)[None]
    return D.Fz_t[idx], D.rain_t[idx]


def shuffle_O(x, L, gen=None):
    """permute O rows (first L-6 positions) independently per sample; R (last 6) untouched."""
    nO = L - RW
    if nO <= 0:
        return x
    r = torch.rand(x.shape[0], nO, device=x.device, generator=gen)
    p = r.argsort(1)
    return torch.cat([torch.gather(x[:, :nO], 1, p[:, :, None].expand(-1, -1, x.shape[2])), x[:, nO:]], 1)


def make_input(D, o_t, L, arm, sstats=None, gen=None):
    if arm == 'recent':
        return window(D, o_t, RW)[0]
    x, r = window(D, o_t, L)
    if arm == 'ordered':
        return x
    if arm == 'shuffled':
        return shuffle_O(x, L, gen)
    if arm == 'summary':
        S = summary_feats(x[:, :L - RW], r[:, :L - RW])
        if sstats is not None:
            S = (S - sstats[0]) / sstats[1]
        return torch.cat([x[:, L - RW:].flatten(1), S], 1)
    raise ValueError(arm)


def build(fam, L, arm):
    Lin = RW if arm == 'recent' else L
    if fam == 'mlp':
        d = RW * 8 + 33 if arm == 'summary' else Lin * 8
        return MLPm(d)
    return GRUm(Lin) if fam == 'gru' else TFm(Lin)


def predict(m, D, o, L, arm, sstats, gen_seed):
    m.eval()
    out = []
    g = torch.Generator(device=DEV).manual_seed(gen_seed)
    with torch.no_grad():
        for i in range(0, len(o), 4096):
            ot = torch.tensor(o[i:i + 4096], device=DEV)
            out.append(m(make_input(D, ot, L, arm, sstats, g)).float().cpu().numpy())
    return np.concatenate(out)


def train(D, fam, L, arm, task, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m = build(fam, L, arm).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    tgt = {k: (D.Y[k] if task == 'real' else D.C[L][k]) for k in D.O}
    sstats = None
    if arm == 'summary':
        sub = torch.tensor(D.O['fit'][::10], device=DEV)
        S = torch.cat([summary_feats(*[a[:, :L - RW] for a in window(D, sub[i:i + 8192], L)]) for i in range(0, len(sub), 8192)])
        sstats = (S.mean(0), S.std(0) + 1e-6)
    w = torch.tensor(1 / D.yvar if task == 'real' else np.ones(2), dtype=torch.float32, device=DEV)
    ytr = torch.tensor(tgt['fit'], device=DEV)
    otr = torch.tensor(D.O['fit'], device=DEV)
    g = torch.Generator(device='cpu').manual_seed(seed)
    gs = torch.Generator(device=DEV).manual_seed(seed + 555)
    best, state, hist = np.inf, None, []
    for ep in range(EPOCHS):
        m.train()
        for b in torch.randperm(len(otr), generator=g).split(BS):
            b = b.to(DEV)
            opt.zero_grad()
            loss = (((m(make_input(D, otr[b], L, arm, sstats, gs)) - ytr[b]) ** 2).mean(0) * w).sum()
            loss.backward(); opt.step()
        p = predict(m, D, D.O['inner'], L, arm, sstats, 10007 + seed)
        yi = tgt['inner']
        if task == 'real':
            sc = float(((np.clip(p[:, 0], 0, None) - yi[:, 0]) ** 2).mean())
        else:
            sc = float(((p - yi) ** 2).mean(0).sum())
        hist.append(sc)
        if sc < best:
            best, state = sc, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state)
    p = predict(m, D, D.O['val'], L, arm, sstats, 10007 + seed)
    if task == 'real':
        p = np.clip(p, 0, None)
    return p, dict(inner_hist=hist, best_epoch=int(np.argmin(hist)), params=sum(q.numel() for q in m.parameters()))


def run_family(D, fam, od):
    jobs = []
    for L in LS:
        for arm in ('ordered', 'shuffled'):
            jobs.append((L, arm, 'ctrl', 0))
            jobs += [(L, arm, 'real', s) for s in RR.SEEDS]
    jobs += [(RW, 'recent', 'real', s) for s in RR.SEEDS]
    if fam == 'mlp':
        jobs += [(L, 'summary', 'real', s) for L in LS for s in RR.SEEDS]
    P, info = {}, {}
    t0 = time.time()
    for L, arm, task, s in jobs:
        key = f'{fam}|{task}|{arm}|L{L}|s{s}'
        P[key], info[key] = train(D, fam, L, arm, task, s)
        print(f'  {key} best_ep {info[key]["best_epoch"]} inner {min(info[key]["inner_hist"]):.4f} ({time.time() - t0:.0f}s)', flush=True)
        np.savez_compressed(f'{od}/preds_{fam}.npz', **P)
        json.dump(info, open(f'{od}/info_{fam}.json', 'w'), indent=1)


def run_retr(D, od):
    """aligned retrieval (rainlong_retr Stage 2 scoring, 6 h) on the controls."""
    L = 36
    C1, C2, _ = controls(D.Fz, D.rain, L)
    f = np.stack([C1, C2], 1)[D.O['fit']]
    Cn = (np.stack([C1, C2], 1) - f.mean(0)) / f.std(0)
    cand = np.where(RR.window_ok(D.valid))[0]
    res, P = {}, {}
    for split in ('inner', 'val'):
        o = D.O[split]
        re, av = RR.retrieve(D.Fz, cand, o, ['10y'])
        assert (av['10y'] >= RR.K).all()
        cj = cand[re['10y'][0]]
        for arm in ('ordered', 'shuffled'):
            sc = RR.scores(arm, D.Fz, D.rain, None, o, cj, 0, None)
            if split == 'inner':
                res[f'sbar_{arm}'] = float(np.median(sc.std(1)))
            P[(split, arm)] = (sc, cj)
    out, info = {}, {}
    for arm in ('ordered', 'shuffled'):
        sbar = res[f'sbar_{arm}']
        for c in range(2):
            def pred(split, tau):
                sc, cj = P[(split, arm)]
                return (RR.softmax(tau * sc / sbar) * Cn[cj, c]).sum(1)
            yi = Cn[D.O['inner'], c]
            msk = D.has[L]['inner'] if c == 1 else np.ones(len(yi), bool)
            mse = {tau: float(((pred('inner', tau) - yi)[msk] ** 2).mean()) for tau in RR.TAUS}
            tau = min(mse, key=mse.get)
            info[f'retr|ctrl|{arm}|L36|C{c + 1}'] = dict(tau=tau, inner_mse=mse, sbar=sbar)
            out[f'retr|ctrl|{arm}|L36|s0|C{c + 1}'] = pred('val', tau).astype(np.float32)
    np.savez_compressed(f'{od}/preds_retr.npz', **out)
    json.dump(info, open(f'{od}/info_retr.json', 'w'), indent=1)
    print(json.dumps(info, indent=1))


def main():
    fam = sys.argv[1]
    od = sys.argv[2] if len(sys.argv) > 2 else 'pat347/orderprobe'
    os.makedirs(od, exist_ok=True)
    t0 = time.time()
    D = Data()
    print('origins', {k: len(v) for k, v in D.O.items()}, f'({time.time() - t0:.0f}s)', flush=True)
    if fam == 'mlp':
        np.savez_compressed(f'{od}/targets_val.npz', origin=D.O['val'], Y=D.Y['val'], wet=D.rain[D.O['val']] > 0,
                            **{f'C_L{L}': D.C[L]['val'] for L in LS}, **{f'has_L{L}': D.has[L]['val'] for L in LS},
                            B=RR.block_len(D.Y['fit'][:, 0]))
    if fam == 'retr':
        run_retr(D, od)
    else:
        run_family(D, fam, od)
    print('done', f'({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
