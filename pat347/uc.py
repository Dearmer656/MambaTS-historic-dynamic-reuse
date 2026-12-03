"""PAT-347 use-case feasibility screen (review 779f08ac; lambda protocol of the user's final confirmation d6afcdd8).
Registered before any result (this docstring is committed before the first run). No new model, frozen RKR pat347/fc/fc_H96.pt,
same 216 candidates and readouts, L = H = 96, original splits. Weather first, Traffic as the boundary control (ETTm1 deferred).
This round evaluates the VALIDATION split only; the test split is touched only if the val gate below passes (separate locked run).

Events (defined from observed data X[<t] only; no Y, no forecast error, no model outcome):
  Weather  per channel on the train-standardised series: a(t) = mean X[t-8:t] - mean X[t-16:t-8];
           thresholds from the train distribution of |a| (train origins): up = a >= q95, down = a <= -q95, stable = |a| <= q50.
           Channels with q95 <= 1e-6 are excluded (reported).
  Traffic  baseline(h) = median of X[h - 168k], k = 1..4 (causal, same hour of week); res = X - baseline;
           scale(hour of day, sensor) = 1.4826 median |res| over TRAIN hours only (floor 1e-3); z = res / scale;
           flat(h) = std of X[h-23 .. h] < 1e-6 or baseline missing (past window only, no future mask) -> z = 0;
           hit = |z| > 6 (original threshold); net(h) = |median over sensors of z(h)| > 1.5.
           local event at origin t: hit[t-1] and hit[t-2] (>= 2 observed hours) and neither hour network-wide;
           network event: the same but at least one of the two hours network-wide (reported separately);
           calm reference: 5% random sample (seed 0) of the remaining val queries.
  Distinct events = runs of consecutive triggered origins of one channel.
Short-horizon main metric: Weather h1-32 (5 h 20 min), Traffic h1-6 (6 h); full H96 (Weather 16 h, Traffic 4 days) also reported.
Arms (fixed shape mass M per query, seasonal weights unchanged; active only on event queries, r elsewhere):
  d1_full   cos(dX, dP) over the full 96-step window (round-1 feature)
  d1_old64  cos(dX, dP) over the older 64 steps X[t-96:t-32] / P[s-96:s-32]   (earlier path)
  rec_rms   -RMS(Xn[-32:] - Rn_j[-32:])                                        (recent-state control)
  rec_cos   cos of the centred last 32 steps of Xn and Rn_j                    (recent-state control)
  score = l_S + lam f, lam = sigma_l * g, g in (0, .25, .5, 1, 2, 4) (6 points incl. the no-op); sigma_l = median over a
  train sample (300 seeded origins x all channels) of the population std of the valid shape logits (queries with >= 2 valid).
  Selection per dataset, event category and arm: val short-horizon MSE on that category, argmin, ties -> nearer the no-op.
Diagnostics: counts, frequency, share of r SSE, N_eff = 1 / sum pi^2, shape mass M; fixed-family-mass single-shape oracle
  r_j* = r_seas + M V_j (min over valid shape j) and the global top-5 single-candidate oracle (offline references only);
  tie-aware (average-rank) Spearman between -E_j (short-horizon candidate MSE) and l, d1_full, d1_old64, rec_rms, rec_cos over the
  200 shape candidates (queries with all 200 valid; undefined when either side is constant, counted);
  matched pairs in event queries: same age bucket, |s_i - s_j| >= 96, |d cos|, |d l|, |d recent RMS|, |d end value|,
  |d daily phase| each <= 0.25 x (train-event median within-query std); high earlier-path difference = |d d1_old64| above the
  train-event median of matched pairs; per query concordant / discordant / tied counts for each feature (tie = zero difference in
  the feature or in E), reported pooled and query-averaged; clip flags use the PRE-clip readout values.
Use-case gate (exploratory, val; does not change any earlier gate): for Weather up, Weather down or Traffic local, with >= 30
  distinct events and >= 10 time blocks (96 val origins) containing events: a path arm (d1_old64 or d1_full) lowers the category's
  short-horizon MSE by >= 3% vs r with block-bootstrap CI upper < 0, AND beats both rec_rms and rec_cos on the same metric with CI
  upper < 0. Selection and evaluation share the val split (selection bias acknowledged). Fewer events/blocks -> descriptive only.
usage: python -m pat347.uc DATASET [smoke]"""
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from pat347 import ct_data as cd
from pat347 import fc_official as fc
from pat347 import rr

H, NSE, TOLF = 96, rr.NSE, 0.25
G = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
ARMS = ('d1_full', 'd1_old64', 'rec_rms', 'rec_cos')
FEATS = ('l',) + ARMS
HS = {'weather': 32, 'traffic': 6}
N_TRAIN_SAMPLE, N_TRAIN_EVENTS = 300, 3000


def weather_flags(S, o_val):
    X = S.X
    cs = torch.cat([torch.zeros(1, S.C, device=X.device), X.cumsum(0)])
    t = torch.arange(16, len(X) + 1, device=X.device)
    a = torch.full((len(X) + 1, S.C), float('nan'), device=X.device)
    a[16:] = ((cs[t] - cs[t - 8]) - (cs[t - 8] - cs[t - 16])) / 8
    otr = cd.origins(S, 'train', H).to(X.device)
    at = a[otr].abs()
    q95, q50 = at.quantile(0.95, dim=0), at.quantile(0.5, dim=0)
    excl = q95 <= 1e-6
    def fl(o):
        v = a[o.to(X.device)]
        ok = ~excl[None]
        return dict(up=(v >= q95) & ok, down=(v <= -q95) & ok, stable=(v.abs() <= q50) & ok)
    return fl(otr), fl(o_val), dict(q95=q95.tolist(), q50=q50.tolist(), excluded=int(excl.sum()))


def traffic_flags(S, o_val):
    X = S.X.double().cpu().numpy()
    T, C = X.shape
    dates = pd.to_datetime(pd.read_csv('dataset/traffic/traffic.csv', usecols=['date'])['date'])
    hod = dates.dt.hour.values
    lag = np.stack([np.r_[np.full((168 * k, C), np.nan), X[:-168 * k]] for k in range(1, 5)])
    base = np.nanmedian(lag, 0)
    res = X - base
    tr = np.arange(T) < S.b[0]
    sc = np.stack([np.nanmedian(np.abs(res[(hod == h) & tr]), 0) * 1.4826 for h in range(24)])
    z = res / np.maximum(sc[hod], 1e-3)
    roll = pd.DataFrame(X).rolling(24, min_periods=24).std().values          # window [h-23, h]: past and present only
    flat = (np.nan_to_num(roll, nan=0.0) < 1e-6) | np.isnan(base)
    z[flat] = 0.0
    z = np.nan_to_num(z)
    hit = np.abs(z) > 6.0
    net = np.abs(np.median(z, 1)) > 1.5
    def fl(o):
        o = o.numpy()
        h1, h2 = hit[o - 1], hit[o - 2]
        n = (net[o - 1] | net[o - 2])[:, None]
        both = h1 & h2
        return dict(local=torch.tensor(both & ~n), network=torch.tensor(both & n))
    otr = cd.origins(S, 'train', H)
    ftr, fva = fl(otr), fl(o_val)
    g = torch.Generator().manual_seed(0)
    rest = ~(fva['local'] | fva['network'])
    fva['calm'] = rest & (torch.rand(rest.shape, generator=g) < 0.05)
    dev = S.X.device
    return ({k: v.to(dev) for k, v in ftr.items()}, {k: v.to(dev) for k, v in fva.items()},
            dict(flat_frac=float(flat.mean()), net_hours=int(net.sum()), hit_frac=float(hit.mean())))


def runs(mask):
    """distinct events = runs of consecutive True along origins, per channel; mask [n_orig, C]."""
    m = mask.int()
    starts = (m[1:] > m[:-1]).sum(0) + m[0]
    return int(starts.sum())


@torch.no_grad()
def batch(S, rkr, t, c, pt, hs):
    b = rr.batch(S, rkr, t, c, pt)
    dev = S.X.device
    vs = b['valid'][:, NSE:]
    A = cd.arrays(S, t, c, b['s'], H, pt)
    kq = torch.arange(-fc.LQ, 0, device=dev)
    X = S.X[t[:, None] + kq, c[:, None]]
    s = b['s'][:, NSE:]
    P = S.X[s[..., None] + kq, c[:, None, None]]
    d1o, _, _ = rr.cosv(X[:, :64].diff(dim=-1)[:, None], P[..., :64].diff(dim=-1))
    f = dict(d1_full=b['f']['d1'], d1_old64=torch.where(vs, d1o, torch.zeros_like(d1o)), rec_rms=b['f']['rec_rms'],
             rec_cos=b['f']['rec_cos'])
    # pre-clip shape readouts (prefix and continuation)
    mu, sd = S.ws
    kh = torch.arange(H, device=dev)
    mc, scc = mu[s, c[:, None]][..., None], sd[s, c[:, None]].clamp_min(fc.SD_FLOOR)[..., None]
    mq, sq = mu[t, c].view(-1, 1, 1), sd[t, c].clamp_min(fc.SD_FLOOR).view(-1, 1, 1)
    cont = S.X[s[..., None] + kh, c[:, None, None]]
    raw = torch.cat([mq + sq / scc * (P - mc), mq + sq / scc * (cont - mc)], -1)
    clip = (raw.abs() >= fc.CLIP).any(-1) & vs
    lag = (t[:, None] - s).float()
    ph = torch.remainder(lag, S.day)
    ph = torch.minimum(ph, S.day - ph) / (S.day / 2)
    Es = (b['Y'][:, None, :hs] - b['V'][..., :hs]).square().mean(-1)
    return dict(b=b, f=f, vs=vs, Es=Es, end=A['Rn'][:, NSE:, -1], ph=ph, clip=clip, l=b['l'][:, NSE:])


def preds(bb, sigma_l):
    """list over (arm, g) of predictions [B, H]; r first."""
    b = bb['b']
    out = []
    for k in ARMS:
        for g in G:
            p = rr.reweight_shape(b['pi'], b['l'][:, NSE:] + (g * sigma_l) * bb['f'][k], b['valid'])
            out.append((p[..., None] * b['V']).sum(1))
    return out


def avg_rank_spearman(a, b):
    """tie-aware Spearman per row (numpy [n, m]); nan when either row is constant."""
    from scipy.stats import rankdata
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra, rb = ra - ra.mean(1, keepdims=True), rb - rb.mean(1, keepdims=True)
    den = np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1)
    return np.where(den > 0, (ra * rb).sum(1) / np.where(den > 0, den, 1), np.nan)


def matched(S, bb, tol):
    b = bb['b']
    vs = bb['vs']
    lag_days = (b['t'][:, None] - b['s'][:, NSE:]).float() / S.day
    ab = torch.bucketize(lag_days, torch.tensor(rr.AGE_EDGES, device=vs.device), right=True)
    d = lambda x: (x[:, :, None] - x[:, None, :]).abs()
    n = vs.shape[1]
    tri = torch.ones(n, n, dtype=torch.bool, device=vs.device).triu(1)
    s = b['s'][:, NSE:].float()
    lS = bb['l'].masked_fill(~vs, 0.0)
    m = vs[:, :, None] & vs[:, None, :] & tri & (ab[:, :, None] == ab[:, None, :]) & (d(s) >= 96)
    for key, x in (('cos', b['cs'][:, NSE:]), ('l', lS), ('e', -bb['f']['rec_rms']), ('end', bb['end']), ('ph', bb['ph'])):
        m &= d(x) <= TOLF * tol[key]
    return m


def within_std(x, vs):
    return rr.within_std(x, vs)


def run(S, rkr, pt, tt, cc, cat, oi, sigma_l, tol, thr, hs, log, smoke, keep_preds=True):
    dev = S.X.device
    bs = min(512, max(32, int(2.5e8 // ((S.K + fc.Q_DIST) * fc.LQ))))
    Q = dict(cat=[], oi=[], t=[], c=[], neff=[], M=[], clip=[], sse_s=[], sse_f=[], sae_s=[], sae_f=[], or_fm_s=[], or_fm_f=[],
             or_t5_s=[], or_t5_f=[], spear=[], pairs=[])
    stdv = {k: [] for k in ('cos', 'l', 'e', 'end', 'ph')}
    mdd = []
    cases = []
    t0 = time.time()
    for i in range(0, len(tt), bs):
        sl = slice(i, i + bs)
        t, c = tt[sl].to(dev), cc[sl].to(dev)
        bb = batch(S, rkr, t, c, pt, hs)
        b, vs = bb['b'], bb['vs']
        B = len(t)
        Q['cat'].append(cat[sl]); Q['oi'].append(oi[sl]); Q['t'].append(tt[sl]); Q['c'].append(cc[sl])
        Q['neff'].append((1.0 / b['pi'].square().sum(1)).cpu()); Q['M'].append(b['pi'][:, NSE:].sum(1).cpu())
        Q['clip'].append(bb['clip'].sum(1).cpu())
        if keep_preds:
            ys = preds(bb, sigma_l)
            Y = b['Y']
            Q['sse_s'].append(torch.stack([(y[:, :hs] - Y[:, :hs]).square().mean(1) for y in ys], 1).cpu())
            Q['sse_f'].append(torch.stack([(y - Y).square().mean(1) for y in ys], 1).cpu())
            Q['sae_s'].append(torch.stack([(y[:, :hs] - Y[:, :hs]).abs().mean(1) for y in ys], 1).cpu())
            Q['sae_f'].append(torch.stack([(y - Y).abs().mean(1) for y in ys], 1).cpu())
            rseas = (b['pi'][:, :NSE, None] * b['V'][:, :NSE]).sum(1)
            M = b['pi'][:, NSE:].sum(1)
            rj = rseas[:, None] + M[:, None, None] * b['V'][:, NSE:]
            es = (rj[..., :hs] - Y[:, None, :hs]).square().mean(-1).masked_fill(~vs, math.inf)
            ef = (rj - Y[:, None]).square().mean(-1).masked_fill(~vs, math.inf)
            r = ys[0]
            okq = vs.any(1)
            Q['or_fm_s'].append(torch.where(okq, es.min(1).values, (r[:, :hs] - Y[:, :hs]).square().mean(1)).cpu())
            Q['or_fm_f'].append(torch.where(okq, ef.min(1).values, (r - Y).square().mean(1)).cpu())
            top = b['pi'].topk(5, 1).indices
            E5s = (b['V'][..., :hs] - Y[:, None, :hs]).square().mean(-1).gather(1, top)
            Q['or_t5_s'].append(E5s.min(1).values.cpu()); Q['or_t5_f'].append(b['E'].gather(1, top).min(1).values.cpu())
            full = vs.all(1)
            sp = np.full((B, len(FEATS)), np.nan)
            if full.any():
                negE = (-bb['Es'][full][:, NSE:]).cpu().double().numpy()
                fv = dict(l=bb['l'][full], **{k: bb['f'][k][full] for k in ARMS})
                for j, k in enumerate(FEATS):
                    sp[full.cpu().numpy(), j] = avg_rank_spearman(fv[k].cpu().double().numpy(), negE)
            Q['spear'].append(torch.tensor(sp))
        en = vs.sum(1) >= 2
        for k, x in (('cos', b['cs'][:, NSE:]), ('l', bb['l'].masked_fill(~vs, 0.0)), ('e', -bb['f']['rec_rms']), ('end', bb['end']),
                     ('ph', bb['ph'])):
            stdv[k].append(within_std(x, vs)[en].cpu())
        if tol is not None:
            pm = matched(S, bb, tol)
            dd = {k: (bb['f'][k][:, :, None] - bb['f'][k][:, None, :]) for k in ARMS}
            dE = bb['Es'][:, NSE:, None] - bb['Es'][:, None, NSE:]
            if thr is None:
                mdd.append(dd['d1_old64'].abs()[pm].cpu())
            else:
                hi = pm & (dd['d1_old64'].abs() > thr)
                lo = pm & ~(dd['d1_old64'].abs() > thr)
                row = [pm.sum((1, 2)), hi.sum((1, 2)), (dE.abs() * hi).sum((1, 2)), (dE.abs() * lo).sum((1, 2))]
                for k in ARMS:
                    tie = (dd[k] == 0) | (dE == 0)
                    conc = (torch.sign(dd[k]) == -torch.sign(dE)) & ~tie
                    disc = (torch.sign(dd[k]) == torch.sign(dE)) & ~tie
                    row += [(conc & hi).sum((1, 2)), (disc & hi).sum((1, 2)), (tie & hi).sum((1, 2))]
                Q['pairs'].append(torch.stack([x.double() for x in row], 1).cpu())
                if hi.any():
                    q, ii, jj = hi.nonzero(as_tuple=True)
                    v = dE[q, ii, jj]
                    conc = (torch.sign(dd['d1_old64'][q, ii, jj]) == -torch.sign(v))
                    for sel_, kind in ((conc, 'supports'), (~conc, 'counter')):
                        if sel_.any():
                            idx = torch.nonzero(sel_)[:, 0]
                            top = idx[v[idx].abs().topk(min(3, len(idx))).indices]
                            for k_ in top.tolist():
                                qq, a_, b_ = int(q[k_]), int(ii[k_]) + NSE, int(jj[k_]) + NSE
                                cases.append(dict(kind=kind, cat=int(cat[i + qq]), t=int(t[qq]), c=int(c[qq]), s_i=int(b['s'][qq, a_]),
                                                  s_j=int(b['s'][qq, b_]), old_i=float(bb['f']['d1_old64'][qq, a_ - NSE]),
                                                  old_j=float(bb['f']['d1_old64'][qq, b_ - NSE]), E_i=float(bb['Es'][qq, a_]),
                                                  E_j=float(bb['Es'][qq, b_]), pi_i=float(b['pi'][qq, a_]),
                                                  pi_j=float(b['pi'][qq, b_]), dE=float(abs(v[k_]))))
                    cases = sorted(cases, key=lambda x: -x['dE'])[:400]
        if (i // bs) % 100 == 0:
            log(f'  {i + B}/{len(tt)} queries ({time.time() - t0:.0f}s)')
        if smoke and i // bs >= 3:
            break
    out = {k: (torch.cat(v) if v and torch.is_tensor(v[0]) else v) for k, v in Q.items()}
    out['stdv'] = {k: torch.cat(v) for k, v in stdv.items()}
    out['mdd'] = torch.cat(mdd) if mdd else torch.zeros(0)
    out['cases'] = cases
    return out


def main():
    ds, smoke = sys.argv[1], len(sys.argv) > 2 and sys.argv[2] == 'smoke'
    dev, hs = 'cuda', HS[ds]
    od = f'pat347/uc/{ds}' + ('_smoke' if smoke else '')
    os.makedirs(od, exist_ok=True)
    logf = open(f'{od}/log.txt', 'w')

    def log(m):
        print(m, flush=True); logf.write(m + '\n'); logf.flush()
    S = fc.Series(ds, './dataset', dev)
    rkr, sha = cd.load_rkr(H, dev)
    pt = cd.ptype(S, dev)
    o_val = cd.origins(S, 'val', H)
    ftr, fva, info = (weather_flags if ds == 'weather' else traffic_flags)(S, o_val)
    cats = list(fva)
    log(f'{ds}: C={S.C} sha {sha} hs={hs} smoke={smoke} | {json.dumps(info) if ds != "weather" else "excluded " + str(info["excluded"])}')
    for k in cats:
        log(f'  val {k}: {int(fva[k].sum())} queries, {runs(fva[k])} distinct events | train {int(ftr[k].sum()) if k in ftr else "-"}')
    # sigma_l (train sample, all queries)
    o_tr = cd.origins(S, 'train', H)
    o_s = o_tr[torch.randperm(len(o_tr), generator=torch.Generator().manual_seed(0))[:N_TRAIN_SAMPLE]].sort().values
    tq, cq = torch.meshgrid(o_s, torch.arange(S.C), indexing='ij')
    tq, cq = tq.reshape(-1), cq.reshape(-1)
    A = run(S, rkr, pt, tq, cq, torch.zeros(len(tq), dtype=torch.long), torch.zeros(len(tq), dtype=torch.long), 0.0, None, None, hs,
            log, smoke, keep_preds=False)
    sigma_l = float(A['stdv']['l'].median())
    # train event sample (tolerances, threshold)
    ek = 'up' if ds == 'weather' else 'local'
    evm = (ftr[ek] | ftr['down']) if ds == 'weather' else ftr[ek]
    oi_tr, c_tr = torch.nonzero(evm.cpu(), as_tuple=True)
    pick = torch.randperm(len(oi_tr), generator=torch.Generator().manual_seed(0))[:N_TRAIN_EVENTS].sort().values
    te, ce = o_tr[oi_tr[pick]], c_tr[pick]
    z0 = torch.zeros(len(te), dtype=torch.long)
    B1 = run(S, rkr, pt, te, ce, z0, z0, sigma_l, None, None, hs, log, smoke, keep_preds=False)
    tol = {k: float(v.median()) for k, v in B1['stdv'].items()}
    B2 = run(S, rkr, pt, te, ce, z0, z0, sigma_l, tol, None, hs, log, smoke, keep_preds=False)
    thr = float(B2['mdd'].median()) if len(B2['mdd']) else float('nan')
    U = dict(sigma_l=sigma_l, n_sigma_queries=len(A['stdv']['l']), tol=tol, thr_old64=thr, n_train_event_queries=len(te),
             train_matched_pairs=len(B2['mdd']), sha=sha, info={k: v for k, v in info.items() if k not in ('q95', 'q50')},
             cats=cats)
    json.dump(U, open(f'{od}/units.json', 'w'), indent=1)
    log(f'units {json.dumps(U)}')
    # val: every event / reference query
    tl, cl, kl, ol = [], [], [], []
    for ci, k in enumerate(cats):
        oo, ch = torch.nonzero(fva[k].cpu(), as_tuple=True)
        tl.append(o_val[oo]); cl.append(ch); kl.append(torch.full((len(oo),), ci)); ol.append(oo)
    tt, cc, cat, oi = torch.cat(tl), torch.cat(cl), torch.cat(kl), torch.cat(ol)
    order = torch.argsort(tt * S.C + cc)
    tt, cc, cat, oi = tt[order], cc[order], cat[order], oi[order]
    log(f'== val: {len(tt)} queries over {len(cats)} categories')
    R = run(S, rkr, pt, tt, cc, cat, oi, sigma_l, tol, thr, hs, log, smoke)
    R['cats'], R['n_val_origins'], R['cfg'] = cats, len(o_val), [(k, g) for k in ARMS for g in G]
    R['distinct'] = {k: runs(fva[k]) for k in cats}
    R['n_all_val_queries'] = len(o_val) * S.C
    torch.save(R, f'{od}/val.pt')
    nul = [i for i, (k, g) in enumerate(R['cfg']) if g == 0.0]
    dmax = float((R['sse_f'][:, nul] - R['sse_f'][:, :1]).abs().max())
    log(f'  null configs max |sse - sse_r| {dmax:.2e}')
    assert dmax < 1e-5
    log('done')


if __name__ == '__main__':
    main()
