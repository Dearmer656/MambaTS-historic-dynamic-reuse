"""PAT-347: direction-1 component table at H96 / H336 vs FreshCast r, iTransformer+FreshCast (s3047) and official Timer-XL
(L672, rope, seed 2021; per-origin test MSE in pat347/err). Paired bootstrap over test origins (2000 resamples, seed 0).
usage: python pat347/vs_all.py"""
import os

import numpy as np

D = [('ETTm1', 'M1', 'M1', 'out'), ('weather', 'W', 'W', 'out_weather'), ('traffic', 'T', 'TRA', 'out_traffic'),
     ('ETTh2', 'E', 'E2', 'out_ETTh2'), ('ETTm2', 'M2', 'M2', 'out_ETTm2'), ('electricity', 'EL', 'ECL', 'out_electricity')]
TAGS = ['r_vonly_rope', 'rx_full_rope', 'r_full_rope', 'r_full_path']
STEP = {'r_vonly_rope': None, 'rx_full_rope': 'r_vonly_rope', 'r_full_rope': 'rx_full_rope', 'r_full_path': 'r_full_rope'}
rng = np.random.default_rng(0)


def ci(a, b, n=2000):
    i = rng.integers(0, len(a), (n, len(a)))
    d = a[i].mean(1) / b[i].mean(1) - 1
    lo, hi = np.percentile(d, [2.5, 97.5])
    s = '' if lo > 0 or hi < 0 else ' ns'
    return f'{100 * (a.mean() / b.mean() - 1):+6.2f}%{s}'


for H in (96, 336):
    print(f'######## H{H}')
    for ds, code, tx, out in D:
        suf = '' if H == 96 else f'_H{H}'
        out = f'pat347/top1/{out}' if H == 96 else f'pat347/top1/out_{ds}{suf}'
        t = np.load(f'pat347/top1/{ds}_top1{suf}.npz')['test_t']
        it = np.load(f'pat347/fc/eval_po/itr_{code}_H{H}_s3047_perorigin.npz')
        assert np.array_equal(t, it['t']), ds
        fc = it['fc']
        f = f'pat347/err/p347_{tx}_dir_rope_H{H}.npz'
        txl = np.load(f)['mse'] if os.path.exists(f) else None
        if txl is not None:
            assert len(txl) == len(t), (ds, len(txl), len(t))
        z = {g: np.load(f'{out}/{g}.npz') for g in TAGS if os.path.exists(f'{out}/{g}.npz')}
        if not z:
            print(f'== {ds}: no runs yet'); continue
        r = next(iter(z.values()))['r']
        print(f'== {ds}: r {r.mean():.5f} | iTr+FC {fc.mean():.5f} | Timer-XL {txl.mean() if txl is not None else float("nan"):.5f}'
              f' | Timer-XL vs r {ci(txl, r) if txl is not None else "-"} | iTr+FC vs r {ci(fc, r)}')
        for g, v in z.items():
            m = v['model']
            p = STEP[g]
            st = ci(m, r) if p is None else (ci(m, z[p]['model']) if p in z else '-')
            print(f'  {g:13s} {m.mean():.5f} | step {st} | vs r {ci(m, r)} | vs iTr+FC {ci(m, fc)} | vs TXL {ci(m, txl) if txl is not None else "-"}')
