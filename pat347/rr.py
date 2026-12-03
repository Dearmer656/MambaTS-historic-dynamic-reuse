"""PAT-347 path-dependent historical retrieval, round 1 (task 75d2b684, review 5a655331, registration a851e8e1 approved 2026-12-04):
candidate diagnostics + low-cost reranking of the frozen FreshCast RKR. No training; same 216 candidates and readouts V_j.
Registered before any result (this docstring is committed before the first run).

Setup: L = H = 96, original splits, frozen RKR pat347/fc/fc_H96.pt, Weather / Traffic / ETTm1, all channels.
  l_j = exp(b0) s_theta(z_j) (pre-softmax RKR logit, -inf on invalid), pi = softmax(l) (asserted == RKR output), r = sum pi_j V_j.
  S = the 200 shape candidates (index 16..215, valid ones); seasonal = 8 daily + 8 weekly independent candidates (index 0..15).
Path / control features (shape candidates only; computed on the train-standardised series S.X, causal: query X[t-96:t], candidate
prefix x[s-96:s], s <= t - H):
  d1      cos(dX, dP)        first differences of query and raw candidate prefix (positive-affine invariant -> = on R')
  d2      cos(d2X, d2P)      second differences (independent diagnostic arm, no smoothing)
  rec_rms -RMS(Xn[-32:] - Rn_j[-32:])   query-scale end-state distance (Rn = R' on the query RevIN scale, = ct_data.arrays)
  rec_cos cos(centred last 32 steps of X, of P)
  zero norm (|v| <= 1e-6) -> cosine 0, counted. Flat queries (query window sd <= 0.01 floor) are a separate reported stratum and
  stay in the main metric.
Fixed-shape-mass reweighting (main arms): M = sum_{j in S} pi_j; pi'_j = pi_j for seasonal; pi'_j = M softmax_S(score)_j for shape;
  M = 0 -> unchanged. Arms (grid fixed here; selection on the FULL validation split, by MSE, argmin, ties -> the earlier grid point):
  d1, d2, rec_rms, rec_cos   score = l + lam * f, lam = g * u_f, g in G = (0, .25, .5, 1, 2, 4); u_f = sigma_l / sigma_f with
                             sigma_l, sigma_f = median over train-sample queries of the within-query std over valid shape candidates
                             (one unit per dataset and feature, so every feature gets the same logit-spread budget).
  shape_temp                 score = tau * l, tau in (1, .5, .75, 1.5, 2, 3)
  Global controls (change family mass):
  glob_temp                  pi' = softmax(tau * l) over all 216, same tau grid
  fam_bias                   l + b * sigma_l on the 16 seasonal candidates (daily and weekly share b), b in (0, -2, -1, -.5, .5, 1, 2)
  d1_glob                    supplementary: l + lam * d1 on shape, softmax over all 216 (family mass reported)
  Every arm contains its null point (= r; exact for the seasonal weights, float rounding only for renormalised shape weights).
Diagnostics (Y used offline only, never for prediction or selection):
  headroom   MSE of r, of the top-weight candidate, oracle best single candidate among all valid, among the top-5 pi, among valid shape.
  derivative fixed-M d MSE / d lam at lam = 0 per feature: dr = M sum_S w_j (f_j - fbar) V_j, dMSE = (2/H)(r - Y)^T dr (train sample
             and val); mean, fraction of queries / origins with negative derivative.
  ranking    within-query Spearman between -E_j (E_j = mean_h (Y - V_j)^2) and each of l, d1, d2, rec_rms, rec_cos over shape
             candidates (queries with all 200 shape candidates valid); within-query Pearson corr(d1, cs) and std of cs over S.
  pairs      shape-candidate pairs in the same query: same age bucket (lag in days: <1, 1-7, 7-28, 28-112, >=112), |s_i - s_j| >= 96
             (also >= 192), |d cos| <= 0.25 tol_cos, |d l| <= 0.25 tol_l, |d end-distance| <= 0.25 tol_e (tol = train median
             within-query std). High path difference = |d d1| above the train median of matched |d d1|. Reported: coverage
             (matched pairs, queries with >= 1 pair), mean |dE| and concordance P(higher d1 -> lower E) for high / low path difference.
             Pair cases (largest |dE| among high-|d d1| pairs) saved by index for plots; events merged in rr_report.
  counts     clip (+-1000) triggered on valid shape R'/V, zero-norm d1/d2, flat queries.
Outputs: pat347/rr/{ds}/{split}.pt (per-origin sums per config, per-lead sums, diagnostics) and units.json; no candidate arrays cached.
Gates (registered):
  Gate 1 (headroom): >= 100 matched pairs (>= 96 rule) on val and top-5 oracle MSE <= 0.9 x r MSE on val; reported per dataset.
  Gate 2 (continue): on Weather or Traffic, d1 (val-selected) test MSE vs r <= -3% with moving-block bootstrap (block 96 origins)
         CI upper < 0, AND d1 beats each of glob_temp, shape_temp, fam_bias, rec_rms, rec_cos (each val-selected) with CI upper < 0.
         ETTm1 reported separately; d2 and d1_glob reported, not gated. Test fully exploratory; also reported on the last 20% of
         test origins (fixed in advance, report only).
usage: python -m pat347.rr DATASET [smoke]"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

from pat347 import ct_data as cd
from pat347 import fc_official as fc

H, NSE, EPS, TOLF = 96, 2 * fc.J, 1e-6, 0.25
G = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
TAU = (1.0, 0.5, 0.75, 1.5, 2.0, 3.0)
FAM = (0.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0)
FEATS = ('d1', 'd2', 'rec_rms', 'rec_cos')
AGE_EDGES = (1.0, 7.0, 28.0, 112.0)
N_TRAIN_SAMPLE = 300


def logits(rkr, z, valid):
    zn = (z - rkr.zm) / rkr.zs
    sc = rkr.lin(zn)[..., 0] + rkr.mlp(zn)[..., 0]
    return (rkr.b0.exp() * sc).masked_fill(~valid, -math.inf)


def cosv(a, b):
    """cosine over the last dim, 0 where either norm <= EPS; also returns the zero-norm mask of b and of a."""
    na, nb = a.norm(dim=-1), b.norm(dim=-1)
    z = (na <= EPS) | (nb <= EPS)
    c = (a * b).sum(-1) / (na * nb).clamp_min(1e-30)
    return torch.where(z, torch.zeros_like(c), c), nb <= EPS, na <= EPS


@torch.no_grad()
def batch(S, rkr, t, c, pt):
    """everything for queries (t, c) [B]: logits, weights, V (standardised), Y, shape features [B, 200], flags."""
    dev = S.X.device
    sp = cd.build_safe(S, t, c, H)
    valid, s = sp['valid'], sp['s']
    l = logits(rkr, sp['z'], valid)
    pi = torch.softmax(l, -1)
    pr = rkr(sp['z'], valid)
    assert torch.allclose(pi, pr, atol=1e-6), float((pi - pr).abs().max())
    A = cd.arrays(S, t, c, s, H, pt)
    V = fc.readout(S, t, c, s, sp['p'], H)
    kq = torch.arange(-fc.LQ, 0, device=dev)
    X = S.X[t[:, None] + kq, c[:, None]]
    P = S.X[s[:, NSE:, None] + kq, c[:, None, None]]                     # raw prefixes of shape candidates [B, 200, 96]
    vs = valid[:, NSE:]
    d1, z1c, z1q = cosv(X.diff(dim=-1)[:, None], P.diff(dim=-1))
    d2, z2c, z2q = cosv(X.diff(n=2, dim=-1)[:, None], P.diff(n=2, dim=-1))
    xc = X[:, -32:] - X[:, -32:].mean(-1, keepdim=True)
    pc = P[..., -32:] - P[..., -32:].mean(-1, keepdim=True)
    rc, _, _ = cosv(xc[:, None], pc)
    e = (A['Xn'][:, None, -32:] - A['Rn'][:, NSE:, -32:]).square().mean(-1).sqrt()
    f = dict(d1=d1, d2=d2, rec_rms=-e, rec_cos=rc)
    f = {k: torch.where(vs, v, torch.zeros_like(v)) for k, v in f.items()}
    Y = A['Y']
    E = (Y[:, None] - V).square().mean(-1)                                  # [B, 216] (diagnostic only)
    clip = (((A['Rn'][:, NSE:].abs() * A['sq'][:, None, None] + A['mq'][:, None, None].abs()) >= fc.CLIP * 0.999).any(-1)
            | (V[:, NSE:].abs() >= fc.CLIP * 0.999).any(-1)) & vs
    flat = S.ws[1][t, c] <= fc.SD_FLOOR
    return dict(l=l, pi=pi, valid=valid, V=V, Y=Y, E=E, f=f, e=e, cs=sp['cos'], s=s, t=t, c=c, flat=flat, clip=clip,
                z1=(z1c & vs).sum(), z1q=z1q[:, 0].sum(), z2=(z2c & vs).sum(), z2q=z2q[:, 0].sum(), nsh=vs.sum())


def reweight_shape(pi, score, valid):
    """fixed shape mass: seasonal pi unchanged, shape = M softmax_S(score); M = 0 or no valid shape -> pi unchanged."""
    vs = valid[:, NSE:]
    M = pi[:, NSE:].sum(1, keepdim=True)
    w = torch.softmax(score.masked_fill(~vs, -math.inf), -1).nan_to_num(0.0)
    sh = torch.where(vs.any(1, keepdim=True), M * w, pi[:, NSE:])
    return torch.cat([pi[:, :NSE], sh], 1)


def configs(units, sig_l):
    """[(arm, value, fn(b) -> pi')]; value = the grid point (g for features, tau, b)."""
    cf = []
    for k in FEATS:
        for g in G:
            cf.append((k, g, lambda b, k=k, g=g: reweight_shape(b['pi'], b['l'][:, NSE:] + g * units[k] * b['f'][k], b['valid'])))
    for tau in TAU:
        cf.append(('shape_temp', tau, lambda b, tau=tau: reweight_shape(b['pi'], tau * b['l'][:, NSE:], b['valid'])))
    for tau in TAU:
        cf.append(('glob_temp', tau, lambda b, tau=tau: torch.softmax(tau * b['l'], -1)))
    for fb in FAM:
        def fam(b, fb=fb):
            l = b['l'].clone(); l[:, :NSE] = l[:, :NSE] + fb * sig_l
            return torch.softmax(l, -1)
        cf.append(('fam_bias', fb, fam))
    for g in G:
        def glob(b, g=g):
            l = b['l'].clone(); l[:, NSE:] = l[:, NSE:] + g * units['d1'] * b['f']['d1']
            return torch.softmax(l, -1)
        cf.append(('d1_glob', g, glob))
    return cf


def within_std(x, vs):
    """std over valid shape candidates per query (population), [B]."""
    n = vs.sum(1).clamp_min(1)
    m = torch.where(vs, x, torch.zeros_like(x)).sum(1) / n
    return (torch.where(vs, (x - m[:, None]).square(), torch.zeros_like(x)).sum(1) / n).sqrt()


def deriv(b, f):
    """fixed-M d MSE / d lam at lam = 0 per query (lam in raw feature units)."""
    vs = b['valid'][:, NSE:]
    piS = b['pi'][:, NSE:]
    M = piS.sum(1, keepdim=True)
    w = (piS / M.clamp_min(1e-30)) * vs
    fb = (w * f).sum(1, keepdim=True)
    dr = M * ((w * (f - fb))[..., None] * b['V'][:, NSE:]).sum(1)
    r = (b['pi'][..., None] * b['V']).sum(1)
    return 2.0 / H * ((r - b['Y']) * dr).sum(1)


def ranks(x):
    return x.argsort(-1).argsort(-1).float()


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ra, rb = ra - ra.mean(-1, keepdim=True), rb - rb.mean(-1, keepdim=True)
    return (ra * rb).sum(-1) / (ra.norm(dim=-1) * rb.norm(dim=-1)).clamp_min(1e-12)


def age_bucket(S, b):
    lag = (b['t'][:, None] - b['s'][:, NSE:]).float() / S.day
    return torch.bucketize(lag, torch.tensor(AGE_EDGES, device=lag.device), right=True)


def pair_masks(S, b, tol, gap):
    """matched shape pairs [B, 200, 200] (upper triangle)."""
    vs = b['valid'][:, NSE:]
    ab = age_bucket(S, b)
    s = b['s'][:, NSE:].float()
    cs, l, e = b['cs'][:, NSE:], b['l'][:, NSE:].masked_fill(~vs, 0.0), b['e']
    d = lambda x: (x[:, :, None] - x[:, None, :]).abs()
    n = vs.shape[1]
    tri = torch.ones(n, n, dtype=torch.bool, device=vs.device).triu(1)
    m = (vs[:, :, None] & vs[:, None, :] & tri & (ab[:, :, None] == ab[:, None, :])
         & (d(cs) <= TOLF * tol['cos']) & (d(l) <= TOLF * tol['l']) & (d(e) <= TOLF * tol['e']))
    return m & (d(s) >= gap)


class Acc:
    """per-origin and per-lead accumulators for every config."""

    def __init__(self, n_cfg, n_orig, dev):
        z = lambda *sh: torch.zeros(*sh, dtype=torch.float64, device=dev)
        self.sse, self.sae, self.n = z(n_cfg, n_orig), z(n_cfg, n_orig), z(n_orig)
        self.sse_flat, self.n_flat = z(n_cfg, n_orig), z(n_orig)
        self.lead = z(n_cfg, H)
        self.mass = z(n_cfg)                                                # summed shape mass after reweighting
        self.nq = 0


def run_split(S, rkr, pt, o, cf, units, tol, thr, smoke, log, train_sample=False):
    dev = S.X.device
    bs = max(32, int(2.5e8 // ((S.K + fc.Q_DIST) * fc.LQ)))
    bs = min(bs, 512)
    tt, cc = torch.meshgrid(o.to(dev), torch.arange(S.C, device=dev), indexing='ij')
    oi = torch.arange(len(o), device=dev)[:, None].expand(-1, S.C).reshape(-1)
    tt, cc = tt.reshape(-1), cc.reshape(-1)
    acc = Acc(len(cf), len(o), dev) if cf is not None else None
    D = {k: 0.0 for k in ('mse_r', 'mse_top1', 'mse_or_all', 'mse_or_top5', 'mse_or_shape', 'nq', 'nflat', 'clip', 'z1', 'z1q', 'z2',
                           'z2q', 'nsh', 'shape_mass')}
    der = {k: [] for k in FEATS}
    der_o = {k: torch.zeros(len(o), dtype=torch.float64, device=dev) for k in FEATS}
    sp_acc = {k: [] for k in ('l',) + FEATS}
    corr, csd = [], []
    pstat = {g: dict(n=0, q=0, hi_n=0, lo_n=0, hi_dE=0.0, lo_dE=0.0, hi_conc=0, lo_conc=0) for g in (96, 192)}
    stdv = {k: [] for k in ('l', 'cos', 'e') + FEATS}
    mdd1 = []
    cases = []
    t0 = time.time()
    for i in range(0, len(tt), bs):
        sl = slice(i, i + bs)
        b = batch(S, rkr, tt[sl], cc[sl], pt)
        vs = b['valid'][:, NSE:]
        B = len(b['t'])
        r = (b['pi'][..., None] * b['V']).sum(1)
        err_r = (r - b['Y']).square().mean(1)
        D['mse_r'] += float(err_r.sum()); D['nq'] += B; D['nflat'] += int(b['flat'].sum())
        E = b['E'].masked_fill(~b['valid'], math.inf)
        D['mse_top1'] += float(b['E'].gather(1, b['pi'].argmax(1, keepdim=True)).sum())
        D['mse_or_all'] += float(E.min(1).values.sum())
        D['mse_or_top5'] += float(E.gather(1, b['pi'].topk(5, 1).indices).min(1).values.sum())
        D['mse_or_shape'] += float(torch.where(vs.any(1), E[:, NSE:].min(1).values, err_r).sum())
        D['clip'] += int(b['clip'].sum()); D['shape_mass'] += float(b['pi'][:, NSE:].sum())
        for k in ('z1', 'z1q', 'z2', 'z2q', 'nsh'):
            D[k] += int(b[k])
        # within-query spreads (units / tolerances; train sample) and rank / corr diagnostics
        lS = b['l'][:, NSE:].masked_fill(~vs, 0.0)
        enough = vs.sum(1) >= 2
        for k, x in (('l', lS), ('cos', b['cs'][:, NSE:]), ('e', b['e'])) + tuple((k, b['f'][k]) for k in FEATS):
            stdv[k].append(within_std(x, vs)[enough].cpu())
        full = vs.all(1)
        if full.any():
            negE = -b['E'][full][:, NSE:]
            sp_acc['l'].append(spearman(lS[full], negE).cpu())
            for k in FEATS:
                sp_acc[k].append(spearman(b['f'][k][full], negE).cpu())
            a, cS = b['f']['d1'][full], b['cs'][full][:, NSE:]
            a, cS = a - a.mean(-1, keepdim=True), cS - cS.mean(-1, keepdim=True)
            corr.append(((a * cS).sum(-1) / (a.norm(dim=-1) * cS.norm(dim=-1)).clamp_min(1e-12)).cpu())
            csd.append(b['cs'][full][:, NSE:].std(-1).cpu())
        for k in FEATS:
            dv = deriv(b, b['f'][k]) * units.get(k, 1.0)
            der[k].append(dv.cpu()); der_o[k].index_add_(0, oi[sl], dv.double())
        if tol is not None:
            for gap in (96, 192):
                pm = pair_masks(S, b, tol, gap)
                n = int(pm.sum()); ps = pstat[gap]
                ps['n'] += n; ps['q'] += int(pm.any(-1).any(-1).sum())
                if n:
                    d1 = b['f']['d1']
                    dd = (d1[:, :, None] - d1[:, None, :])[pm]
                    ES = b['E'][:, NSE:]
                    dE = (ES[:, :, None] - ES[:, None, :])[pm]
                    if thr is None:
                        if gap == 96:
                            mdd1.append(dd.abs().cpu())
                    else:
                        conc = (torch.sign(dd) == -torch.sign(dE)) & (dd != 0)
                        hi = dd.abs() > thr
                        ps['hi_n'] += int(hi.sum()); ps['lo_n'] += int((~hi).sum())
                        ps['hi_dE'] += float(dE.abs()[hi].sum()); ps['lo_dE'] += float(dE.abs()[~hi].sum())
                        ps['hi_conc'] += int(conc[hi].sum()); ps['lo_conc'] += int(conc[~hi].sum())
                        if gap == 96 and hi.any():
                            q, ii, jj = pm.nonzero(as_tuple=True)
                            top = (dE.abs() * hi).topk(min(5, int(hi.sum()))).indices
                            for k_ in top.tolist():
                                qq, a_, b_ = int(q[k_]), int(ii[k_]) + NSE, int(jj[k_]) + NSE
                                cases.append(dict(t=int(b['t'][qq]), c=int(b['c'][qq]), i=a_, j=b_, s_i=int(b['s'][qq, a_]),
                                                  s_j=int(b['s'][qq, b_]), d1_i=float(b['f']['d1'][qq, a_ - NSE]),
                                                  d1_j=float(b['f']['d1'][qq, b_ - NSE]), E_i=float(b['E'][qq, a_]),
                                                  E_j=float(b['E'][qq, b_]), pi_i=float(b['pi'][qq, a_]), pi_j=float(b['pi'][qq, b_]),
                                                  dE=float(abs(b['E'][qq, a_] - b['E'][qq, b_]))))
                            cases = sorted(cases, key=lambda x: -x['dE'])[:200]
        if acc is not None:
            for ci, (_, _, fn) in enumerate(cf):
                p = fn(b)
                y = (p[..., None] * b['V']).sum(1)
                se = (y - b['Y']).square()
                acc.sse[ci].index_add_(0, oi[sl], se.mean(1).double())
                acc.sae[ci].index_add_(0, oi[sl], (y - b['Y']).abs().mean(1).double())
                acc.sse_flat[ci].index_add_(0, oi[sl], (se.mean(1) * b['flat']).double())
                acc.lead[ci] += se.sum(0).double()
                acc.mass[ci] += float(p[:, NSE:].sum())
            acc.n.index_add_(0, oi[sl], torch.ones(B, dtype=torch.float64, device=dev))
            acc.n_flat.index_add_(0, oi[sl], b['flat'].double())
            acc.nq += B
        if i // bs % 200 == 0:
            log(f'  {i + B}/{len(tt)} queries ({time.time() - t0:.0f}s)')
        if smoke and i // bs >= 3:
            break
    out = dict(D=D, stdv={k: torch.cat(v) for k, v in stdv.items()},
               spear={k: torch.cat(v) if v else torch.zeros(0) for k, v in sp_acc.items()},
               corr=torch.cat(corr) if corr else torch.zeros(0), csd=torch.cat(csd) if csd else torch.zeros(0),
               der={k: torch.cat(v) for k, v in der.items()}, der_o={k: v.cpu() for k, v in der_o.items()},
               pstat=pstat, cases=cases, mdd1=torch.cat(mdd1) if mdd1 else torch.zeros(0))
    if acc is not None:
        out['acc'] = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in vars(acc).items()}
    return out


def main():
    ds, smoke = sys.argv[1], len(sys.argv) > 2 and sys.argv[2] == 'smoke'
    dev = 'cuda'
    out_dir = f'pat347/rr/{ds}' + ('_smoke' if smoke else '')
    os.makedirs(out_dir, exist_ok=True)
    logf = open(f'{out_dir}/log.txt', 'w')

    def log(m):
        print(m, flush=True); logf.write(m + '\n'); logf.flush()
    S = fc.Series(ds, './dataset', dev)
    rkr, sha = cd.load_rkr(H, dev)
    pt = cd.ptype(S, dev)
    log(f'{ds}: C={S.C} rkr sha {sha} smoke={smoke}')
    o_tr = cd.origins(S, 'train', H)
    o_tr = o_tr[torch.randperm(len(o_tr), generator=torch.Generator().manual_seed(0))[:N_TRAIN_SAMPLE]].sort().values
    # pass A (train sample): units and tolerances
    A = run_split(S, rkr, pt, o_tr, None, {}, None, None, smoke, log)
    med = {k: float(v.median()) for k, v in A['stdv'].items()}
    units = {k: med['l'] / max(med[k], 1e-12) for k in FEATS}
    tol = dict(cos=med['cos'], l=med['l'], e=med['e'])
    # pass B (train sample): matched |d d1| threshold + derivatives in grid units
    Bt = run_split(S, rkr, pt, o_tr, None, units, tol, None, smoke, log)
    thr = float(Bt['mdd1'].median()) if len(Bt['mdd1']) else float('nan')
    U = dict(sigma=med, units=units, tol=tol, thr_dd1=thr, sha=sha, n_train_origins=len(o_tr),
             train_der={k: dict(mean=float(v.mean()), frac_neg=float((v < 0).float().mean()),
                                frac_neg_origin=float((Bt['der_o'][k] < 0).float().mean())) for k, v in Bt['der'].items()},
             train_pairs_n96=Bt['pstat'][96]['n'])
    json.dump(U, open(f'{out_dir}/units.json', 'w'), indent=1)
    log(f'units {json.dumps(U)}')
    cf = configs(units, med['l'])
    for split in ('val', 'test'):
        o = cd.origins(S, split, H)
        log(f'== {split}: {len(o)} origins x {S.C} channels')
        R = run_split(S, rkr, pt, o, cf, units, tol, thr, smoke, log)
        R['cfg'] = [(a, v) for a, v, _ in cf]
        R['origins'] = o
        torch.save(R, f'{out_dir}/{split}.pt')
        a = R['acc']
        n = a['n'].sum()
        base = float(a['sse'][0].sum() / n)
        # implementation gate: the d1 null config (index 0) == r, and == fc.memory_forecast on the first queries
        assert abs(base - R["D"]["mse_r"] / R["D"]["nq"]) < 1e-5 * base, (base, R['D']['mse_r'] / R['D']['nq'])
        nulls = [ci for ci, (x, v) in enumerate(R['cfg']) if ci == 0 or R['cfg'][ci - 1][0] != x]   # first grid point = null
        nm = {R['cfg'][ci][0]: float(a['sse'][ci].sum() / n) for ci in nulls}
        log(f'  r MSE {base:.6f}; null configs: {nm}')
        assert all(abs(v - base) <= 1e-5 * base for v in nm.values()), nm
    t0 = cd.origins(S, 'test', H)[:4].to(dev)
    tq = t0.repeat_interleave(S.C); cq = torch.arange(S.C, device=dev).repeat(len(t0))
    b = batch(S, rkr, tq, cq, pt)
    r = (b['pi'][..., None] * b['V']).sum(1)
    cf0 = configs(units, med['l'])
    for ci in [ci for ci, x in enumerate(cf0) if ci == 0 or cf0[ci - 1][0] != x[0]]:
        p = cf0[ci][2](b)
        y = (p[..., None] * b['V']).sum(1)
        assert torch.equal(p[:, :NSE], b['pi'][:, :NSE]) or cf0[ci][0] in ('glob_temp', 'fam_bias', 'd1_glob'), cf0[ci][0]
        log(f'  null {cf0[ci][0]}: max|pi\' - pi| {float((p - b["pi"]).abs().max()):.1e} max|y - r| {float((y - r).abs().max()):.1e}')
        assert float((y - r).abs().max()) < 1e-4, cf0[ci][0]
    rf = fc.memory_forecast(S, rkr, tq, cq, H)
    log(f'implementation gate: max|r - fc.memory_forecast| {float((r - rf).abs().max()):.2e}')
    assert float((r - rf).abs().max()) < 1e-4
    log('done')


if __name__ == '__main__':
    main()
