"""PAT-347 uc GPU checks: event flags and the earlier-path feature d1_old64 are causal (perturbing X[t:] leaves them unchanged at
origin t), fixed-mass null configs reproduce r, matched pairs respect the registered constraints. usage: python -m pat347.test_uc"""
import torch

from pat347 import ct_data as cd
from pat347 import fc_official as fc
from pat347 import uc

dev, H = 'cuda', 96
rkr, _ = cd.load_rkr(H, dev)
for ds in ('weather', 'traffic'):
    S = fc.Series(ds, './dataset', dev)
    pt = cd.ptype(S, dev)
    o_val = cd.origins(S, 'val', H)
    flags = uc.weather_flags if ds == 'weather' else uc.traffic_flags
    _, f0, _ = flags(S, o_val)
    for ti in (0, len(o_val) // 2, len(o_val) - 1):
        t = int(o_val[ti])
        X0 = S.X.clone()
        S.X[t:] = S.X[t:] + 5 * torch.randn_like(S.X[t:])
        S.ws = fc.win_stats(S.X)
        _, f1, _ = flags(S, o_val)
        cs = torch.arange(min(S.C, 8), device=dev)
        tq = torch.full((len(cs),), t, device=dev, dtype=torch.long)
        b1 = uc.batch(S, rkr, tq, cs, pt, uc.HS[ds])
        S.X.copy_(X0); S.ws = fc.win_stats(S.X)
        b0 = uc.batch(S, rkr, tq, cs, pt, uc.HS[ds])
        for k in f0:
            if k == 'calm':
                continue
            assert torch.equal(f0[k][: ti + 1], f1[k][: ti + 1]), (ds, k, t, 'flag uses data at or after t')
        for k in uc.ARMS:
            assert torch.allclose(b0['f'][k], b1['f'][k], atol=1e-6), (ds, k)
        for k in ('end', 'ph', 'clip', 'l'):
            assert torch.equal(b0[k].nan_to_num(), b1[k].nan_to_num()), (ds, k)
        ys = uc.preds(b0, 0.7)
        r = (b0['b']['pi'][..., None] * b0['b']['V']).sum(1)
        for i, (a, g) in enumerate([(a, g) for a in uc.ARMS for g in uc.G]):
            if g == 0.0:
                assert float((ys[i] - r).abs().max()) < 1e-4, (ds, a)
        tol = dict(cos=0.05, l=1.0, e=0.2, end=0.3, ph=0.2)
        pm = uc.matched(S, b0, tol)
        q, i, j = pm.nonzero(as_tuple=True)
        s = b0['b']['s'][:, uc.NSE:]
        assert bool(((s[q, i] - s[q, j]).abs() >= 96).all()) and bool((i < j).all())
        assert bool(b0['vs'][q, i].all() and b0['vs'][q, j].all())
    print(f'{ds}: flags / features causal, null configs = r, pair constraints ok')
print('ALL OK')
