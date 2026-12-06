"""Unit checks for pat347/order_probe.py + order_probe_eval.py (run before any result). usage: python pat347/test_order_probe.py SCRATCH_DIR"""
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import order_probe as P  # noqa: E402

scr = sys.argv[1]
D = P.Data()
print('origins', {k: len(v) for k, v in D.O.items()})
for k, o in D.O.items():
    idx = o[:, None] + np.arange(-P.LMAX + 1, P.H36 + 1)[None]
    assert D.valid[idx].all(), k
    assert np.isin(D.year[idx], P.RR.SPLITS[k]).all(), k
print('origins: full 72h+6h span valid and inside split')

rng = np.random.default_rng(0)
for L in P.LS:
    C1, C2, has = P.controls(D.Fz, D.rain, L)
    for t in rng.choice(D.O['val'], 300, replace=False):
        Orows = np.arange(t - L + 1, t - 5)
        assert len(Orows) == L - 6
        h = (L - 6) // 2
        p = D.Fz[Orows, 1].astype(np.float64)
        assert abs(C1[t] - (p[h:].mean() - p[:h].mean())) < 1e-6
        r = D.rain[Orows]
        exp = (np.arange(len(r)) / (len(r) - 1) * r).sum() / r.sum() - 0.5 if r.sum() > 0 else 0.0
        assert abs(C2[t] - exp) < 1e-6 and has[t] == (r.sum() > 0)
    print(f'controls L{L} ok; val has-rain-in-O share {D.has[L]["val"].mean():.3f}; C1/C2 val std {D.C[L]["val"].std(0)}')

o = torch.tensor(D.O['val'][:512], device=P.DEV)
for L in P.LS:
    x, r = P.window(D, o, L)
    assert torch.equal(x[:, -1], D.Fz_t[o]) and x.shape == (512, L, 8)
    g = torch.Generator(device=P.DEV).manual_seed(1)
    xs = P.shuffle_O(x, L, g)
    assert torch.equal(xs[:, L - 6:], x[:, L - 6:]), 'R changed'
    assert torch.allclose(xs[:, :L - 6].sort(1).values, x[:, :L - 6].sort(1).values), 'O multiset changed'
    rowmatch = (xs[:, :L - 6, None, :] == x[:, None, :L - 6, :]).all(-1)                  # rows move together across channels
    assert rowmatch.any(2).all(), 'channels not permuted together'
    assert not torch.equal(xs, x)
    dup = x[:1].expand(64, -1, -1).contiguous()
    ds = P.shuffle_O(dup, L, g)
    assert len({tuple(ds[i, :, 1].tolist()) for i in range(64)}) > 60, 'permutation not independent per sample'
    g1, g2 = torch.Generator(device=P.DEV).manual_seed(5), torch.Generator(device=P.DEV).manual_seed(5)
    assert torch.equal(P.shuffle_O(x, L, g1), P.shuffle_O(x, L, g2)), 'eval shuffle not deterministic'
    S1, S2 = P.summary_feats(x[:, :L - 6], r[:, :L - 6]), P.summary_feats(xs[:, :L - 6], r[:, :L - 6])
    assert torch.allclose(S1, S2, atol=1e-5), 'summary not order-invariant'
    assert torch.equal(P.make_input(D, o, L, 'recent'), x[:, L - 6:])
    for fam in ('mlp', 'gru', 'tf'):
        for arm in ('ordered', 'shuffled', 'recent') + (('summary',) if fam == 'mlp' else ()):
            m = P.build(fam, L, arm).to(P.DEV)
            ss = (torch.zeros(33, device=P.DEV), torch.ones(33, device=P.DEV)) if arm == 'summary' else None
            assert m(P.make_input(D, o, L, arm, ss, g)).shape == (512, 2)
        assert sum(q.numel() for q in P.build(fam, L, 'ordered').parameters()) == sum(q.numel() for q in P.build(fam, L, 'shuffled').parameters())
print('window / shuffle / summary / model shapes ok')

# smoke timing: 2 epochs on 60k fit origins
full = D.O['fit']
D.O['fit'] = full[:60000]; D.Y['fit'] = D.Y['fit'][:60000]
for L in P.LS:
    D.C[L]['fit'] = D.C[L]['fit'][:60000]
P.EPOCHS = 2
for fam in ('mlp', 'gru', 'tf'):
    t0 = time.time()
    p, info = P.train(D, fam, 432, 'shuffled', 'ctrl', 0)
    dt = time.time() - t0
    print(f'smoke {fam} L432 ctrl: {dt:.0f}s for 2 epochs x 60k (+inner/val eval); est full run per model ~{dt / 2 * len(full) / 60000 * 10 / 60:.1f} min (upper bound, incl. eval)')
    assert p.shape == (len(D.O['val']), 2) and np.isfinite(p).all()
D.O['fit'] = full

# eval logic on fake predictions
T = dict(origin=D.O['val'], Y=D.Y['val'], wet=D.rain[D.O['val']] > 0, B=144, **{f'C_L{L}': D.C[L]['val'] for L in P.LS},
         **{f'has_L{L}': D.has[L]['val'] for L in P.LS})
for case in ('r1', 'r2', 'nopass'):
    od = f'{scr}/fake_{case}'
    os.makedirs(od, exist_ok=True)
    np.savez(f'{od}/targets_val.npz', **T)
    n = len(T['origin']); F = {}
    rg = np.random.default_rng(1)
    for fam in ('mlp', 'gru', 'tf'):
        for L in P.LS:
            C = T[f'C_L{L}']
            F[f'{fam}|ctrl|ordered|L{L}|s0'] = C + rg.normal(0, 0.3, C.shape)
            F[f'{fam}|ctrl|shuffled|L{L}|s0'] = C + rg.normal(0, 0.3 if case == 'nopass' else 1.0, C.shape)
            for s in (0, 1, 2):
                base = T['Y'] + rg.normal(0, 0.3, T['Y'].shape)
                F[f'{fam}|real|ordered|L{L}|s{s}'] = base
                F[f'{fam}|real|shuffled|L{L}|s{s}'] = base + (rg.normal(0, 0.3, base.shape) if case == 'r1' else 0)
    np.savez(f'{od}/preds_fake.npz', **F)
    out = subprocess.run([sys.executable, 'pat347/order_probe_eval.py', od], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    dec = out.stdout.strip().splitlines()[-2]
    print(case, '->', dec)
    exp = {'r1': 'reason 1', 'r2': 'reason 2', 'nopass': 'no Step-1 PASS'}[case]
    assert exp in dec, (case, dec)
print('eval decision logic ok')
print('ALL OK')
