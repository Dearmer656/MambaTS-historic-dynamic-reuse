"""PAT-347 use-case screen report (rules registered in pat347/uc.py). Per dataset and event category: counts, frequency, share of
r SSE (all val queries, from pat347/rr/{ds}/val.pt), r MSE short / full, N_eff, shape mass, oracles, tie-aware Spearman, matched
pair concordance (pooled and query-averaged, ties separate), per-arm val curves, selected lambda, short / full MSE vs r and vs the
recent-state controls with a block bootstrap over val origins (block 96 origins, ratio of summed errors), failure rate,
event-gated full-set MSE, gate; pair-case plots (supports / counter). usage: python -m pat347.uc_report [weather traffic]"""
import json
import os
import sys

import numpy as np
import torch

H, B_LEN, NB = 96, 96, 2000
ARMS = ('d1_full', 'd1_old64', 'rec_rms', 'rec_cos')
G = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
GATE_CATS = {'weather': ('up', 'down'), 'traffic': ('local',)}
HS = {'weather': 32, 'traffic': 6}


def boot_ratio(a, b, blk, seed=0):
    """sum(a) / sum(b) - 1 with a block bootstrap: resample the distinct 96-origin blocks containing queries (with replacement)."""
    ub, inv = np.unique(blk, return_inverse=True)
    sa, sb = np.bincount(inv, a), np.bincount(inv, b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ub), (NB, len(ub)))
    d = sa[idx].sum(1) / sb[idx].sum(1) - 1
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(sa.sum() / sb.sum() - 1), float(lo), float(hi)


def f(t):
    return f'{100 * t[0]:+.2f}% [{100 * t[1]:+.2f}, {100 * t[2]:+.2f}]'


def report(ds, out):
    R = torch.load(f'pat347/uc/{ds}/val.pt', weights_only=False)
    U = json.load(open(f'pat347/uc/{ds}/units.json'))
    rv = torch.load(f'pat347/rr/{ds}/val.pt', weights_only=False)['D']
    sse_all = rv['mse_r'] * 1.0                                         # sum over all val queries of per-query full-H MSE of r
    n_all = rv['nq']
    cats, cfg = R['cats'], R['cfg']
    ci_ = {c: i for i, c in enumerate(cfg)}
    cat = R['cat'].numpy()
    blk = (R['oi'].numpy() // B_LEN)
    ss, sf = R['sse_s'].double().numpy(), R['sse_f'].double().numpy()
    as_, af = R['sae_s'].double().numpy(), R['sae_f'].double().numpy()
    res = dict(units=U, cats={})
    print(f'===== {ds}: sigma_l {U["sigma_l"]:.4f} | tol {json.dumps({k: round(v, 4) for k, v in U["tol"].items()})} | thr_old64 '
          f'{U["thr_old64"]:.4f} | train matched pairs {U["train_matched_pairs"]}')
    for k, name in enumerate(cats):
        m = cat == k
        n = int(m.sum())
        if n == 0:
            continue
        r_s, r_f = ss[m, 0], sf[m, 0]
        C = dict(n=n, distinct=R['distinct'][name], blocks=int(len(np.unique(blk[m]))), freq=n / n_all,
                 share_r_sse=float(r_f.sum() / sse_all), r_mse_s=float(r_s.mean()), r_mse_f=float(r_f.mean()),
                 r_mae_s=float(as_[m, 0].mean()), r_mae_f=float(af[m, 0].mean()),
                 neff=float(R['neff'][m].mean()), M=float(R['M'][m].mean()), clip_q=float((R['clip'][m] > 0).float().mean()),
                 or_fm_s=float(R['or_fm_s'][m].mean()), or_fm_f=float(R['or_fm_f'][m].mean()),
                 or_t5_s=float(R['or_t5_s'][m].mean()), or_t5_f=float(R['or_t5_f'][m].mean()))
        sp = R['spear'][m].numpy()
        C['spearman'] = {fn: dict(mean=float(np.nanmean(sp[:, j])) if np.isfinite(sp[:, j]).any() else None,
                                  undefined=float(np.isnan(sp[:, j]).mean())) for j, fn in enumerate(('l',) + ARMS)}
        P = R['pairs'][m].double().numpy() if len(R['pairs']) else np.zeros((n, 16))
        npair, nhi = P[:, 0], P[:, 1]
        C['pairs'] = dict(queries_with_pairs=float((npair > 0).mean()), matched=float(npair.sum()), hi=float(nhi.sum()),
                          hi_mean_dE=float(P[:, 2].sum() / max(nhi.sum(), 1)), lo_mean_dE=float(P[:, 3].sum() / max((npair - nhi).sum(), 1)))
        for j, a in enumerate(ARMS):
            cc, dd, tt = P[:, 4 + 3 * j], P[:, 5 + 3 * j], P[:, 6 + 3 * j]
            q = (cc + dd) > 0
            C['pairs'][a] = dict(conc_pooled=float(cc.sum() / max(cc.sum() + dd.sum(), 1)), tie_rate=float(tt.sum() / max(nhi.sum(), 1)),
                                 conc_query_avg=float((cc[q] / (cc[q] + dd[q])).mean()) if q.any() else None, n_queries=int(q.sum()))
        C['arms'] = {}
        sel = {}
        for a in ARMS:
            idx = [ci_[(a, g)] for g in G]
            curve = ss[m][:, idx].mean(0)
            j = idx[int(np.argmin(curve))]
            sel[a] = j
            worse = float((ss[m, j] > ss[m, 0] + 1e-12).mean())
            gated_full = (sse_all - r_f.sum() + sf[m, j].sum()) / n_all
            C['arms'][a] = dict(g=cfg[j][1], curve_s=[float(x) for x in curve], curve_f=[float(x) for x in sf[m][:, idx].mean(0)],
                                mse_s=float(ss[m, j].mean()), mse_f=float(sf[m, j].mean()), mae_s=float(as_[m, j].mean()),
                                mae_f=float(af[m, j].mean()), vs_r_s=boot_ratio(ss[m, j], r_s, blk[m]),
                                vs_r_f=boot_ratio(sf[m, j], r_f, blk[m]), fail_rate=worse,
                                gated_full_mse=float(gated_full), all_r_full_mse=float(sse_all / n_all))
        for a in ('d1_full', 'd1_old64'):
            C['arms'][a]['vs_controls_s'] = {c: boot_ratio(ss[m, sel[a]], ss[m, sel[c]], blk[m]) for c in ('rec_rms', 'rec_cos')}
        gate = None
        if name in GATE_CATS[ds]:
            enough = C['distinct'] >= 30 and C['blocks'] >= 10
            ok = any(C['arms'][a]['vs_r_s'][0] <= -0.03 and C['arms'][a]['vs_r_s'][2] < 0
                     and all(v[2] < 0 for v in C['arms'][a]['vs_controls_s'].values()) for a in ('d1_full', 'd1_old64'))
            gate = ('PASS' if ok else 'FAIL') if enough else 'descriptive (too few events / blocks)'
        C['gate'] = gate
        res['cats'][name] = C
        print(f'--- {ds} {name}: {n} queries, {C["distinct"]} events, {C["blocks"]} blocks, freq {100 * C["freq"]:.2f}%, '
              f'share of r SSE {100 * C["share_r_sse"]:.2f}% | r MSE short {C["r_mse_s"]:.4f} full {C["r_mse_f"]:.4f} | N_eff '
              f'{C["neff"]:.1f} M {C["M"]:.3f}')
        print(f'    oracle short: fixed-mass single shape {C["or_fm_s"]:.4f} ({100 * (C["or_fm_s"] / C["r_mse_s"] - 1):+.1f}%), '
              f'top-5 single {C["or_t5_s"]:.4f} ({100 * (C["or_t5_s"] / C["r_mse_s"] - 1):+.1f}%)')
        print('    spearman ' + ', '.join(f'{k} {v["mean"]:.3f} (undef {100 * v["undefined"]:.0f}%)' if v['mean'] is not None else f'{k} NA'
                                         for k, v in C['spearman'].items()))
        pp = C['pairs']
        print(f'    pairs: {100 * pp["queries_with_pairs"]:.1f}% queries, matched {pp["matched"]:.0f}, high-old64 {pp["hi"]:.0f}; mean|dE| '
              f'hi {pp["hi_mean_dE"]:.4f} lo {pp["lo_mean_dE"]:.4f}; conc ' + ', '.join(
                  f'{a} {pp[a]["conc_pooled"]:.3f}/{pp[a]["conc_query_avg"] if pp[a]["conc_query_avg"] is None else round(pp[a]["conc_query_avg"], 3)} '
                  f'(tie {100 * pp[a]["tie_rate"]:.0f}%)' for a in ARMS))
        for a, v in C['arms'].items():
            extra = ' | vs ' + '; '.join(f'{c} {f(x)}' for c, x in v['vs_controls_s'].items()) if 'vs_controls_s' in v else ''
            print(f'    {a:9s} g {v["g"]:<4} short {f(v["vs_r_s"])} full {f(v["vs_r_f"])} fail {100 * v["fail_rate"]:.0f}%{extra}')
        print(f'    gate: {gate}')
    res['cases'] = R['cases'][:80]
    out[ds] = res
    return R['cases']


def plot(ds, cases, n=6):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pat347 import fc_official as fc
    S = fc.Series(ds, './dataset', 'cpu')
    mu, sd = S.ws
    os.makedirs(f'pat347/uc/{ds}/cases', exist_ok=True)
    hs = HS[ds]
    for kind in ('supports', 'counter'):
        kept = []
        for cse in sorted([x for x in cases if x['kind'] == kind], key=lambda x: -x['dE']):
            if any(k['c'] == cse['c'] and abs(k['t'] - cse['t']) < H for k in kept):
                continue
            kept.append(cse)
            if len(kept) >= n:
                break
        for i, cse in enumerate(kept):
            t, c = cse['t'], cse['c']
            fig, ax = plt.subplots(figsize=(9, 3.2))
            ax.plot(range(-96, H), S.X[t - 96:t + H, c].numpy(), 'k', lw=1.2, label='query X / future Y')
            for key, col in (('i', 'tab:blue'), ('j', 'tab:red')):
                s = cse[f's_{key}']
                mc, sc = float(mu[s, c]), max(float(sd[s, c]), fc.SD_FLOOR)
                mq, sq = float(mu[t, c]), max(float(sd[t, c]), fc.SD_FLOOR)
                ax.plot(range(-96, H), (mq + sq / sc * (S.X[s - 96:s + H, c] - mc)).numpy(), col, lw=0.9, alpha=0.8,
                        label=f'{key}: lag {t - s}, old64 d1 {cse[f"old_{key}"]:.2f}, pi {cse[f"pi_{key}"]:.3f}, E(h1-{hs}) {cse[f"E_{key}"]:.3f}')
            ax.axvspan(-96, -32, color='grey', alpha=0.08)
            ax.axvline(0, color='grey', lw=0.6); ax.axvline(hs, color='grey', lw=0.6, ls=':')
            ax.set_title(f'{ds} ch{c} t={t} [{kind}]: matched pair (shaded = older 64 steps)', fontsize=9)
            ax.legend(fontsize=7); fig.tight_layout()
            fig.savefig(f'pat347/uc/{ds}/cases/{kind}_{i:02d}.png', dpi=110); plt.close(fig)


if __name__ == '__main__':
    dss = sys.argv[1:] or ['weather', 'traffic']
    out = {}
    for ds in dss:
        if not os.path.exists(f'pat347/uc/{ds}/val.pt'):
            print(f'{ds}: missing'); continue
        plot(ds, report(ds, out))
    json.dump(out, open('pat347/uc/report.json', 'w'), indent=1, default=float)
    print('saved pat347/uc/report.json')
