"""PAT-347 real-world candidate-level transport: summary tables and the pre-registered mechanism gate (task 021a089f).
Fixed before any result of this stage was seen (2026-12-03):
  per-origin MSE = mean over channels and 96 steps of each test origin; comparisons use the moving-block bootstrap over consecutive
  test origins (pat347/boot.py, block = 96, 2000 resamples), on the per-origin errors averaged over the 3 seeds.
  MECHANISM GATE (main control = per-candidate MLP): on Weather or ETTm1, dyn has lower test MSE than cand_mlp in all 3 seeds,
  the seed-averaged MSE is >= 3% lower, and the 95% CI of the relative difference (seed-averaged per-origin errors) is below 0.
  Only then is structured transport (Lie, scaled PaTH) studied further. Traffic is reported either way.
  Also reported: every arm vs r, cand_mlp vs agg_mlp (per-candidate vs aggregate correction), vs direct (no retrieval), vs
  iTransformer + FreshCast (s3047) and official Timer-XL (L672) where per-origin results exist; coverage sum pi m.
usage: python pat347/ct_report.py"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from boot import fmt, rel  # noqa: E402

DS = [('weather', 'W', 'W'), ('ETTm1', 'M1', 'M1'), ('traffic', 'T', 'TRA')]
ARMS = ['zero', 'identity', 'scalar', 'fixed', 'dyn', 'lie', 'cand_mlp', 'agg_mlp', 'avg_full', 'direct']
DET = ('zero', 'identity')                                                     # no parameters: seed 0 only
out = {}
for ds, code, tx in DS:
    base = f'pat347/ct/{ds}'
    runs = {}
    for a in ARMS:
        ss = [0] if a in DET else [0, 1, 2]
        f = [f'{base}/{a}_s{s}.npz' for s in ss]
        if all(os.path.exists(x) for x in f):
            runs[a] = [np.load(x) for x in f]
    if 'zero' not in runs:
        print(f'== {ds}: no runs'); continue
    C = int(runs['zero'][0]['C'])
    t = runs['zero'][0]['test_t']
    po = lambda z, k='mse': z[k].reshape(len(t), C).mean(1)                    # per-origin
    PO = {a: np.mean([po(z) for z in zs], 0) for a, zs in runs.items()}
    w = runs['zero'][0]['w']
    print(f'\n== {ds}: {len(t)} test origins x {C} channels | correctable weight sum pi m: mean {w.mean():.3f}, '
          f'q10/50/90 {np.round(np.quantile(w, [.1, .5, .9]), 3).tolist()}, per-channel mean min {w.reshape(len(t), C).mean(0).min():.3f}')
    r = PO['zero']
    rows = {}
    for a, zs in runs.items():
        m = [float(z['mse'].mean()) for z in zs]
        mae = [float(z['mae'].mean()) for z in zs]
        ps = np.mean([z['psse'].mean(0) / 32 for z in zs], 0)
        info = zs[0]
        rows[a] = dict(mse=m, mae=mae, params=int(info['params']), train_s=float(np.mean([float(z['train_s']) for z in zs])),
                       peak_gb=float(np.mean([float(z['peak_gb']) for z in zs])), patch=ps.tolist(),
                       vs_r=rel(PO[a], r, 96) if a != 'zero' else None,
                       diag=[float(z['cand_cos']) for z in zs] if 'cand_cos' in info.files else None)
        d = rows[a]
        print(f'  {a:9s} MSE {np.mean(m):.5f} {[round(x, 5) for x in m]} | MAE {np.mean(mae):.5f} | patch MSE {np.round(ps, 4).tolist()} | '
              f'vs r {fmt(d["vs_r"]) if d["vs_r"] else "-":>26s} | params {d["params"]:6d} train {d["train_s"]:.0f}s peak {d["peak_gb"]:.1f} GB' +
              (f' | cand cos {np.mean([float(z["cand_cos"]) for z in zs]):.3f} ratio {np.mean([float(z["cand_ratio"]) for z in zs]):.3f} '
               f'grow {float(info["cand_grow"]):.3f}' if 'cand_cos' in info.files else ''))
    pairs = [('dyn', 'cand_mlp'), ('cand_mlp', 'agg_mlp'), ('dyn', 'agg_mlp'), ('cand_mlp', 'avg_full'), ('dyn', 'identity'),
             ('cand_mlp', 'identity'), ('dyn', 'fixed'), ('dyn', 'direct'), ('cand_mlp', 'direct'), ('lie', 'dyn')]
    print('  paired (seed-averaged per-origin errors, block bootstrap):')
    for a, b in pairs:
        if a in PO and b in PO:
            per_seed = [float(x['mse'].mean() / y['mse'].mean() - 1) for x, y in zip(runs[a], runs[b])] if len(runs[a]) == len(runs[b]) else []
            print(f'    {a} vs {b}: {fmt(rel(PO[a], PO[b], 96))} | per seed {[f"{100 * x:+.2f}%" for x in per_seed]}')
    it = f'pat347/fc/eval_po/itr_{code}_H96_s3047_perorigin.npz'
    if os.path.exists(it):
        z = np.load(it)
        assert np.array_equal(z['t'], t)
        for a in ('zero', 'cand_mlp', 'dyn', 'avg_full', 'direct'):
            if a in PO:
                print(f'    {a} vs iTr+FC ({z["fc"].mean():.5f}): {fmt(rel(PO[a], z["fc"], 96))}')
    tf = f'pat347/err/p347_{tx}_dir_rope_H96.npz'
    if os.path.exists(tf):
        txl = np.load(tf)['mse']
        assert len(txl) == len(t)
        for a in ('zero', 'cand_mlp', 'dyn'):
            if a in PO:
                print(f'    {a} vs Timer-XL L672 ({txl.mean():.5f}): {fmt(rel(PO[a], txl, 96))}')
    gate = None
    if ds in ('weather', 'ETTm1') and 'dyn' in runs and 'cand_mlp' in runs:
        seeds = [float(x['mse'].mean()) < float(y['mse'].mean()) for x, y in zip(runs['dyn'], runs['cand_mlp'])]
        m, lo, hi = rel(PO['dyn'], PO['cand_mlp'], 96)
        gate = bool(all(seeds) and m <= -0.03 and hi < 0)
        print(f'  MECHANISM GATE {ds}: dyn < cand_mlp in every seed {all(seeds)}; seed-averaged {100 * m:+.2f}% [{100 * lo:+.2f}, {100 * hi:+.2f}] '
              f'-> {"PASS" if gate else "FAIL"}')
    out[ds] = dict(rows={a: {k: v for k, v in d.items()} for a, d in rows.items()}, gate=gate)
g = [v['gate'] for v in out.values() if v['gate'] is not None]
print(f'\nMECHANISM GATE overall (Weather or ETTm1): {"PASS" if any(g) else "FAIL" if g else "n/a"}')
json.dump(out, open('pat347/ct/report.json', 'w'), indent=1, default=lambda o: list(o) if isinstance(o, tuple) else str(o))
