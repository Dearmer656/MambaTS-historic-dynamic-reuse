"""PAT-347 rr report (registered rules in pat347/rr.py): per-arm selection on the full validation split (MSE argmin, ties -> earlier
grid point), test MSE / MAE vs r with moving-block bootstrap (block = 96 origins), the last 20% of test origins (report only),
flat-query stratum, per-patch MSE, family mass, Gate 1 / Gate 2, diagnostics, pair-case plots (events merged: same channel,
|dt| < 96). usage: python -m pat347.rr_report [weather traffic ETTm1]"""
import json
import os
import sys

import numpy as np
import torch

from pat347.boot import rel, fmt

H, CONTROLS = 96, ('glob_temp', 'shape_temp', 'fam_bias', 'rec_rms', 'rec_cos')
ARMS = ('d1', 'd2', 'rec_rms', 'rec_cos', 'shape_temp', 'glob_temp', 'fam_bias', 'd1_glob')


def per_origin(a, ci, key='sse'):
    return (a[key][ci] / a['n']).numpy()


def summarise(ds, out):
    d = f'pat347/rr/{ds}'
    V, T = torch.load(f'{d}/val.pt', weights_only=False), torch.load(f'{d}/test.pt', weights_only=False)
    U = json.load(open(f'{d}/units.json'))
    cfg = V['cfg']
    av, at = V['acc'], T['acc']
    vm = (av['sse'].sum(1) / av['n'].sum()).numpy()
    tm = (at['sse'].sum(1) / at['n'].sum()).numpy()
    ta = (at['sae'].sum(1) / at['n'].sum()).numpy()
    base_t = per_origin(at, 0)
    n_o = len(base_t)
    last = slice(int(0.8 * n_o), n_o)
    rows, sel = {}, {}
    for arm in ARMS:
        idx = [i for i, (a, _) in enumerate(cfg) if a == arm]
        j = idx[int(np.argmin(vm[idx]))]
        sel[arm] = j
        po = per_origin(at, j)
        fl = (at['sse_flat'][j].sum() / at['n_flat'].sum().clamp_min(1)).item()
        rows[arm] = dict(value=cfg[j][1], val_mse=float(vm[j]), val_curve={str(cfg[i][1]): float(vm[i]) for i in idx},
                         test_mse=float(tm[j]), test_mae=float(ta[j]), vs_r=rel(po, base_t, H), vs_r_last20=rel(po[last], base_t[last], H),
                         flat_mse=fl, shape_mass=float(at['mass'][j] / at['nq']),
                         patch=[float(at['lead'][j][k * 32:(k + 1) * 32].sum() / (at['nq'] * 32)) for k in range(3)])
    r_row = dict(test_mse=float(tm[0]), test_mae=float(ta[0]), flat_mse=float(at['sse_flat'][0].sum() / at['n_flat'].sum().clamp_min(1)),
                 shape_mass=float(at['mass'][0] / at['nq']), patch=[float(at['lead'][0][k * 32:(k + 1) * 32].sum() / (at['nq'] * 32)) for k in range(3)],
                 flat_frac=float(at['n_flat'].sum() / at['n'].sum()))
    d1o = per_origin(at, sel['d1'])
    vs_ctrl = {c: rel(d1o, per_origin(at, sel[c]), H) for c in CONTROLS}
    d2o = per_origin(at, sel['d2'])
    vs_ctrl_d2 = {c: rel(d2o, per_origin(at, sel[c]), H) for c in CONTROLS}
    D = {s: R['D'] for s, R in (('val', V), ('test', T))}
    head = {s: {k: D[s][k] / D[s]['nq'] for k in ('mse_r', 'mse_top1', 'mse_or_all', 'mse_or_top5', 'mse_or_shape')} for s in D}
    ps = {s: R['pstat'] for s, R in (('val', V), ('test', T))}
    pairs = {}
    for s in ps:
        pairs[s] = {}
        for g, p in ps[s].items():
            pairs[s][g] = dict(n=p['n'], queries=p['q'], frac_queries=p['q'] / D[s]['nq'],
                               hi_n=p['hi_n'], lo_n=p['lo_n'],
                               hi_mean_dE=p['hi_dE'] / max(p['hi_n'], 1), lo_mean_dE=p['lo_dE'] / max(p['lo_n'], 1),
                               hi_conc=p['hi_conc'] / max(p['hi_n'], 1), lo_conc=p['lo_conc'] / max(p['lo_n'], 1))
    diag = {}
    for s, R in (('val', V), ('test', T)):
        diag[s] = dict(spearman={k: float(v.mean()) if len(v) else None for k, v in R['spear'].items()},
                       corr_d1_cos=float(R['corr'].mean()) if len(R['corr']) else None,
                       corr_d1_cos_q=np.quantile(R['corr'].numpy(), [.1, .5, .9]).tolist() if len(R['corr']) else None,
                       cos_std_within=np.quantile(R['csd'].numpy(), [.1, .5, .9]).tolist() if len(R['csd']) else None,
                       deriv={k: dict(mean=float(v.mean()), frac_neg=float((v < 0).float().mean()),
                                      frac_neg_origin=float((R['der_o'][k] < 0).float().mean())) for k, v in R['der'].items()},
                       counts=dict(flat=D[s]['nflat'] / D[s]['nq'], clip_cands=D[s]['clip'], zero_d1_cand=D[s]['z1'] / max(D[s]['nsh'], 1),
                                   zero_d1_query=D[s]['z1q'] / D[s]['nq'], zero_d2_cand=D[s]['z2'] / max(D[s]['nsh'], 1),
                                   zero_d2_query=D[s]['z2q'] / D[s]['nq'], shape_mass=D[s]['shape_mass'] / D[s]['nq']))
    g1 = bool(pairs['val'][96]['n'] >= 100 and head['val']['mse_or_top5'] <= 0.9 * head['val']['mse_r'])
    g2 = None
    if ds in ('weather', 'traffic'):
        v = rows['d1']['vs_r']
        g2 = bool(v[0] <= -0.03 and v[2] < 0 and all(vs_ctrl[c][2] < 0 for c in CONTROLS))
    out[ds] = dict(units=U, r=r_row, rows=rows, d1_vs_controls=vs_ctrl, d2_vs_controls=vs_ctrl_d2, headroom=head, pairs=pairs,
                   diag=diag, gate1=g1, gate2=g2, cases=T['cases'][:60])
    print(f'===== {ds}  (C origins test {n_o}; flat queries {100 * r_row["flat_frac"]:.1f}%)')
    print(f'  r: test MSE {r_row["test_mse"]:.5f} MAE {r_row["test_mae"]:.5f} shape mass {r_row["shape_mass"]:.3f}')
    for arm, rw in rows.items():
        print(f'  {arm:10s} sel {rw["value"]:>5} | val {rw["val_mse"]:.5f} | test {rw["test_mse"]:.5f} / {rw["test_mae"]:.5f} | '
              f'vs r {fmt(rw["vs_r"])} | last20 {fmt(rw["vs_r_last20"])} | mass {rw["shape_mass"]:.3f}')
    print('  d1 vs controls: ' + '; '.join(f'{c} {fmt(v)}' for c, v in vs_ctrl.items()))
    print(f'  headroom val {json.dumps({k: round(v, 5) for k, v in head["val"].items()})}')
    print(f'  pairs val {json.dumps(pairs["val"][96])}')
    print(f'  spearman val {json.dumps(diag["val"]["spearman"])} corr(d1,cos) {diag["val"]["corr_d1_cos"]}')
    print(f'  deriv val {json.dumps(diag["val"]["deriv"])}')
    print(f'  Gate 1 {"PASS" if g1 else "FAIL"} | Gate 2 {g2}')
    return T['cases']


def plot_cases(ds, cases, n=8):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pat347 import fc_official as fc
    S = fc.Series(ds, './dataset', 'cpu')
    kept = []
    for cse in sorted(cases, key=lambda x: -x['dE']):
        if any(k['c'] == cse['c'] and abs(k['t'] - cse['t']) < H for k in kept):
            continue
        kept.append(cse)
        if len(kept) >= n:
            break
    os.makedirs(f'pat347/rr/{ds}/cases', exist_ok=True)
    mu, sd = S.ws
    for i, cse in enumerate(kept):
        t, c = cse['t'], cse['c']
        X = S.X[t - 96:t + H, c].numpy()
        fig, ax = plt.subplots(figsize=(9, 3.2))
        ax.plot(range(-96, H), X, 'k', lw=1.2, label='query X / future Y')
        for key, col in (('i', 'tab:blue'), ('j', 'tab:red')):
            s = cse[f's_{key}']
            w = S.X[s - 96:s + H, c]
            mc, sc = float(mu[s, c]), max(float(sd[s, c]), fc.SD_FLOOR)
            mq, sq = float(mu[t, c]), max(float(sd[t, c]), fc.SD_FLOOR)
            y = (mq + sq / sc * (w - mc)).numpy()
            ax.plot(range(-96, H), y, col, lw=0.9, alpha=0.8,
                    label=f'{key}: lag {t - s}, d1 {cse[f"d1_{key}"]:.2f}, pi {cse[f"pi_{key}"]:.3f}, E {cse[f"E_{key}"]:.3f}')
        ax.axvline(0, color='grey', lw=0.6)
        ax.set_title(f'{ds} ch{c} t={t}: matched pair (same age bucket, close cos / logit / end distance)', fontsize=9)
        ax.legend(fontsize=7); fig.tight_layout()
        fig.savefig(f'pat347/rr/{ds}/cases/pair_{i:02d}.png', dpi=110); plt.close(fig)
    return kept


if __name__ == '__main__':
    dss = sys.argv[1:] or ['weather', 'traffic', 'ETTm1']
    out = {}
    for ds in dss:
        if not os.path.exists(f'pat347/rr/{ds}/test.pt'):
            print(f'{ds}: missing'); continue
        cases = summarise(ds, out)
        out[ds]['cases_plotted'] = plot_cases(ds, cases)
    json.dump(out, open('pat347/rr/report.json', 'w'), indent=1, default=float)
    print('saved pat347/rr/report.json')
