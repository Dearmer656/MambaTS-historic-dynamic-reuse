"""PAT-347 order probe: mechanical Step 1 / Step 2 decisions from the saved val predictions (rules in order_probe.py docstring).
usage: python pat347/order_probe_eval.py [OUT=pat347/orderprobe]  -> OUT/res.json"""
import glob
import json
import os
import sys

import numpy as np

LS = (36, 144, 432)
FAMS = ('mlp', 'gru', 'tf')
SEEDS = (0, 1, 2)


class Boot:
    def __init__(s, blk, nb, seed=0):
        ub, s.inv = np.unique(blk, return_inverse=True)
        rng = np.random.default_rng(seed)
        s.cnt = np.stack([np.bincount(d, minlength=len(ub)) for d in rng.integers(0, len(ub), size=(nb, len(ub)))]).astype(np.float64)
        s.nbk = len(ub)

    def ratio(s, sea, seb, m, alpha=0.05):
        """MSE_a / MSE_b - 1 on mask m: estimate, lower, upper (percentile, two-sided alpha)."""
        A = s.cnt @ np.bincount(s.inv[m], sea[m], minlength=s.nbk)
        B = s.cnt @ np.bincount(s.inv[m], seb[m], minlength=s.nbk)
        r = A / B - 1
        return [float(sea[m].mean() / seb[m].mean() - 1), float(np.quantile(r, alpha / 2)), float(np.quantile(r, 1 - alpha / 2))]


def main():
    od = sys.argv[1] if len(sys.argv) > 1 else 'pat347/orderprobe'
    T = np.load(f'{od}/targets_val.npz')
    o, Y, wet, B = T['origin'], T['Y'], T['wet'], int(T['B'])
    P = {}
    for f in glob.glob(f'{od}/preds_*.npz'):
        P.update(dict(np.load(f)))
    blk = (o - o.min()) // B
    bt = Boot(blk, 10000)
    allm = np.ones(len(o), bool)
    res = dict(n=len(o), n_wet=int(wet.sum()), B=B, step1={}, step2={}, mse={})

    # Step 1
    cells = [(f, L) for f in FAMS for L in LS] + [('retr', 36)]
    passed = []
    for f, L in cells:
        C, has = T[f'C_L{L}'], T[f'has_L{L}']
        se = {}
        for arm in ('ordered', 'shuffled'):
            if f == 'retr':
                k1, k2 = f'retr|ctrl|{arm}|L36|s0|C1', f'retr|ctrl|{arm}|L36|s0|C2'
                if k1 not in P:
                    break
                p = np.stack([P[k1], P[k2]], 1)
            else:
                k = f'{f}|ctrl|{arm}|L{L}|s0'
                if k not in P:
                    break
                p = P[k]
            se[arm] = (p - C) ** 2
        if len(se) < 2:
            res['step1'][f'{f}|L{L}'] = 'missing'
            continue
        r1 = bt.ratio(se['ordered'][:, 0], se['shuffled'][:, 0], allm)
        r2 = bt.ratio(se['ordered'][:, 1], se['shuffled'][:, 1], has)
        ok = all(r[0] <= -0.20 and r[2] < 0 for r in (r1, r2))
        res['step1'][f'{f}|L{L}'] = dict(C1=r1, C2_on_rain_in_O=r2, mse={a: [float(se[a][:, 0].mean()), float(se[a][has, 1].mean())] for a in se},
                                        PASS=bool(ok))
        if ok and f != 'retr':
            passed.append((f, L))

    # real-target squared errors, 3-seed mean
    def se_real(f, arm, L, h=0):
        ks = [f'{f}|real|{arm}|L{L}|s{s}' for s in SEEDS]
        if not all(k in P for k in ks):
            return None
        return np.mean([(P[k][:, h] - Y[:, h]) ** 2 for k in ks], 0), [float(((P[k][:, h] - Y[:, h]) ** 2).mean()) for k in ks]

    for f in FAMS:
        for arm, Ls in (('recent', (6,)), ('ordered', LS), ('shuffled', LS), ('summary', LS)):
            for L in Ls:
                for h, hn in ((0, 'Y6'), (1, 'Y36')):
                    r = se_real(f, arm, L, h)
                    if r is not None:
                        res['mse'][f'{f}|{arm}|L{L}|{hn}'] = dict(all=float(r[0].mean()), wet=float(r[0][wet].mean()), dry=float(r[0][~wet].mean()),
                                                               per_seed_all=r[1])

    # Step 2
    k = 2 * len(passed)
    alpha = 0.05 / max(k, 1)
    res['step2']['passed_cells'] = [f'{f}|L{L}' for f, L in passed]
    res['step2']['alpha_adj'] = alpha
    eff = {}
    for f, L in passed:
        a, b = se_real(f, 'ordered', L), se_real(f, 'shuffled', L)
        if a is None or b is None:
            eff[f'{f}|L{L}'] = 'missing'
            continue
        eff[f'{f}|L{L}'] = {sl: bt.ratio(a[0], b[0], m, alpha) for sl, m in (('all', allm), ('wet', wet))}
    res['step2']['order_effect_Y6'] = eff
    rep = {}                                   # reported, unadjusted: every cell incl. non-passed, Y6 and Y36, + ordered vs summary/recent
    for f in FAMS:
        for L in LS:
            for h, hn in ((0, 'Y6'), (1, 'Y36')):
                a, b = se_real(f, 'ordered', L, h), se_real(f, 'shuffled', L, h)
                if a is not None and b is not None:
                    rep[f'{f}|L{L}|{hn}|ord-shuf'] = {sl: bt.ratio(a[0], b[0], m) for sl, m in (('all', allm), ('wet', wet))}
                c = se_real(f, 'recent', 6, h)
                if a is not None and c is not None:
                    rep[f'{f}|L{L}|{hn}|ord-recent'] = {sl: bt.ratio(a[0], c[0], m) for sl, m in (('all', allm), ('wet', wet))}
                d = se_real('mlp', 'summary', L, h)
                if a is not None and d is not None:
                    rep[f'{f}|L{L}|{hn}|ord-mlpsummary'] = {sl: bt.ratio(a[0], d[0], m) for sl, m in (('all', allm), ('wet', wet))}
    res['step2']['reported_unadjusted'] = rep
    vals = [v for e in eff.values() if isinstance(e, dict) for v in e.values()]
    if not passed:
        dec = 'no Step-1 PASS cell: no conclusion from Step 2 (methods cannot use order)'
    elif any(v[0] <= -0.03 and v[2] < 0 for v in vals):
        dec = 'reason 1: order information exists for Y6'
    elif vals and all(v[1] > -0.03 for v in vals) and len(vals) == k:
        dec = 'reason 2: no order effect >= 3% at the tested windows'
    else:
        dec = 'inconclusive'
    res['decision'] = dec
    json.dump(res, open(f'{od}/res.json', 'w'), indent=1)
    print(json.dumps({'step1': {c: (v['PASS'] if isinstance(v, dict) else v) for c, v in res['step1'].items()}, 'step2': eff, 'decision': dec}, indent=1))


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
