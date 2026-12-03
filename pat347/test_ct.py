"""GPU checks for pat347/ct_data.py + ct_model.py (review 46befb07). usage: python -m pat347.test_ct"""
import copy

import numpy as np
import torch

from pat347 import ct_data as cd
from pat347 import fc_official as fc
from pat347.ct_model import CT, cl

dev, H = 'cuda', 96
torch.manual_seed(0)
rkr, sha = cd.load_rkr(H, dev)
ARMS = ('identity', 'scalar', 'fixed', 'dyn', 'lie', 'cand_mlp', 'agg_mlp', 'avg_full', 'direct')


def nets():
    out = {}
    for a in ARMS:
        n = CT(a).to(dev).eval()
        with torch.no_grad():
            for p in n.parameters():
                p.add_(torch.randn_like(p) * ({'dyn': 0.02, 'lie': 0.003}.get(a, 0.1)))   # non-trivial, finite (lie: exp of a large random generator overflows)
        out[a] = n
    return out


NETS = nets()
for ds in ('weather', 'ETTm1', 'traffic'):
    S = fc.Series(ds, './dataset', dev)
    pt = cd.ptype(S, dev)
    # data sanity: finite, no zero-variance channel after standardisation
    assert torch.isfinite(S.X).all(), f'{ds}: non-finite values'
    sdtr = S.X[:S.b[0]].std(0)
    print(f'{ds}: train std of standardised channels min {float(sdtr.min()):.4f} max {float(sdtr.max()):.4f}')
    assert float(sdtr.min()) > 0.5
    T = len(S.X)
    ts = [fc.LQ + S.week, S.b[0] - H, S.b[0], S.b[1] - H, S.b[1], T - H]                  # earliest train, split edges, last test
    C = min(S.C, 24)
    cs = torch.arange(C, device=dev)
    for t0 in ts:
        t = torch.full((C,), t0, device=dev)
        # 1. build_safe == fc.build
        a, b = cd.build_safe(S, t, cs, H), fc.build(S, t, cs, H)
        assert torch.equal(a['s'], b['s']) and torch.equal(a['p'], b['p']) and torch.equal(a['valid'], b['valid'])
        assert torch.allclose(a['z'][a['valid']], b['z'][b['valid']], atol=1e-6)
        s, pi, m, _ = cd.meta(S, rkr, t, cs, H)
        assert torch.allclose(pi, rkr(b['z'], b['valid']), atol=1e-7)
        A = cd.arrays(S, t, cs, s.long(), H, pt)
        # 2. causality: change X[t0:], recompute window stats, keep scaler / RKR / series descriptors / order frozen
        S2 = copy.copy(S)
        X2 = S.X.clone(); X2[t0:] = torch.randn_like(X2[t0:]) * 3
        S2.X, S2.ws = X2, fc.win_stats(X2)
        s2, pi2, m2, _ = cd.meta(S2, rkr, t, cs, H)
        assert torch.equal(s, s2) and torch.equal(m, m2) and torch.allclose(pi, pi2, atol=1e-7), f'{ds} t {t0}: candidates leak'
        A2 = cd.arrays(S2, t, cs, s2.long(), H, pt)
        dmax = {k: float((A[k] - A2[k]).abs().max()) for k in ('Xn', 'Rn', 'Vn', 'mq', 'sq')}
        for k, v in dmax.items():
            assert v < 1e-6, f'{ds} t {t0}: {k} leaks ({v})'
        with torch.no_grad():
            for an, n in NETS.items():
                y1, y2 = n(A['Xn'], A['Rn'], A['Vn'], pi, m), n(A2['Xn'], A2['Rn'], A2['Vn'], pi2, m2)
                y3 = n(A['Xn'].clone(), A['Rn'].clone(), A['Vn'].clone(), pi.clone(), m.clone())   # same input, re-run
                assert torch.isfinite(y1).all() and torch.isfinite(y2).all(), f'{an}: non-finite test prediction'
                rel = float((y1 - y2).abs().max() / y1.abs().max().clamp_min(1))
                if rel > 1e-5:
                    print(f'  {ds} t {t0} {an}: rel diff {rel:.2e}, |y| max {float(y1.abs().max()):.2e}, input max diffs {dmax}, rerun diff {float((y1 - y3).abs().max()):.2e}')
                assert rel < 1e-4, f'{ds} t {t0} {an}: prediction leaks (rel {rel})'
        # 3. correctable continuations are contiguous and before t; tiled seasonal are excluded
        p = pt[None].expand(C, -1)
        assert bool((~m | (s.long() + H <= t[:, None])).all())
        tiled = (p > 0) & (p < H)
        assert not bool(m[tiled].any())
        assert torch.equal(m, a['valid'] & ~tiled)
    print(f'{ds}: build_safe == fc.build, causality at {ts}, m rule ok | daily P {S.day}: tiled {S.day < H}')

# model invariants on Weather
S = fc.Series('weather', './dataset', dev)
pt = cd.ptype(S, dev)
t = torch.arange(30000, 30064, device=dev); c = torch.arange(64, device=dev) % S.C
s, pi, m, _ = cd.meta(S, rkr, t, c, H)
A = cd.arrays(S, t, c, s.long(), H, pt)
r = fc.memory_forecast(S, rkr, t, c, H)
with torch.no_grad():
    rn = CT('zero').to(dev)(A['Xn'], A['Rn'], A['Vn'], pi, m)
    assert (A['mq'][:, None] + A['sq'][:, None] * rn - r).abs().max() < 1e-4, 'zero arm != r'
    # normalisation: R' rule by hand (shape: affine of the prefix with the candidate window stats; seasonal: raw)
    mu, sd = S.ws
    for b, j in ((0, 3), (5, 10), (7, 20), (9, 150)):
        sj = int(s[b, j]); tq, cq = int(t[b]), int(c[b])
        pre = S.X[sj - 96:sj, cq]
        if int(pt[j]) > 0:
            ref = pre
        else:
            ref = (mu[tq, cq] + sd[tq, cq].clamp_min(0.01) / sd[sj, cq].clamp_min(0.01) * (pre - mu[sj, cq])).clamp(-1000, 1000)
        assert torch.allclose(A['Rn'][b, j] * A['sq'][b] + A['mq'][b], ref, atol=1e-4), (b, j)
        assert torch.allclose(A['Xn'][b] * A['sq'][b] + A['mq'][b], S.X[tq - 96:tq, cq], atol=1e-5)
    # identity: every patch's correction = sum pi m delta_0 (patch alignment)
    d0 = A['Xn'][:, -32:][:, None] - A['Rn'][..., -32:]
    yi = CT('identity').to(dev)(A['Xn'], A['Rn'], A['Vn'], pi, m)
    ci = ((pi * m)[..., None] * d0).sum(1)
    assert torch.allclose((yi - rn).view(-1, 3, 32), ci[:, None].expand(-1, 3, -1), atol=1e-5)
    # agg_mlp starts at the identity prediction; avg_full starts at r
    assert torch.allclose(CT('agg_mlp').to(dev)(A['Xn'], A['Rn'], A['Vn'], pi, m), yi, atol=1e-5)
    assert torch.allclose(CT('avg_full').to(dev)(A['Xn'], A['Rn'], A['Vn'], pi, m), rn, atol=1e-6)
    for an, n in NETS.items():
        y = n(A['Xn'], A['Rn'], A['Vn'], pi, m)
        if an in ('avg_full', 'direct'):
            continue
        # m all zero -> r (agg too); permutation of candidates -> same; one-hot pi -> single-candidate prediction
        assert torch.allclose(n(A['Xn'], A['Rn'], A['Vn'], pi, torch.zeros_like(m)), rn, atol=1e-5), an
        perm = torch.randperm(cd.NC, device=dev)
        assert torch.allclose(n(A['Xn'], A['Rn'][:, perm], A['Vn'][:, perm], pi[:, perm], m[:, perm]), y, atol=1e-4), an
        if an == 'agg_mlp':
            continue
        j = 20
        oh = torch.zeros_like(pi); oh[:, j] = 1
        mm = torch.ones_like(m)
        y1, dh = n(A['Xn'], A['Rn'], A['Vn'], oh, mm, need_dhat=True)
        assert torch.allclose(y1, A['Vn'][:, j] + dh[:, j].reshape(len(t), 96), atol=1e-5), an
    # dyn: explicit A2 A1 A0 order (non-commutative)
    n = NETS['dyn']
    a = torch.cat([A['Rn'][..., -32:, None].transpose(-1, -2), A['Vn'].reshape(64, cd.NC, 3, 32)], -2)
    G = [torch.eye(32, device=dev) + n.net(cl(a[:, :, k])).view(64, cd.NC, 32, 32) for k in range(3)]
    d = d0
    for k in range(3):
        d = (G[k] @ d[..., None])[..., 0]
    _, dh = n(A['Xn'], A['Rn'], A['Vn'], pi, m, need_dhat=True)
    sc_ = float(d.abs().max()); dd_ = float((dh[:, :, 2] - d).abs().max()); print(f'dyn order: max diff {dd_:.2e} scale {sc_:.2e}')
    assert dd_ <= 1e-5 * max(1.0, sc_), 'dyn order'
    rev = (G[0] @ (G[1] @ (G[2] @ d0[..., None])))[..., 0]
    assert (rev - d).abs().max() > 1e-3 * max(1.0, sc_), 'test matrices commute; order check is vacuous'
    # cand_mlp causal range: patch k must not depend on a_k or later
    n = NETS['cand_mlp']
    _, dh = n(A['Xn'], A['Rn'], A['Vn'], pi, m, need_dhat=True)
    V2 = A['Vn'].clone(); V2[..., 64:] += 1.0                                            # change a_3 only
    _, dh2 = n(A['Xn'], A['Rn'], V2, pi, m, need_dhat=True)
    assert torch.allclose(dh, dh2, atol=1e-6), 'cand_mlp reads a_3'
    V3 = A['Vn'].clone(); V3[..., 32:64] += 1.0                                          # change a_2: patches 1, 2 fixed
    _, dh3 = n(A['Xn'], A['Rn'], V3, pi, m, need_dhat=True)
    assert torch.allclose(dh[:, :, :2], dh3[:, :, :2], atol=1e-6) and (dh[:, :, 2] - dh3[:, :, 2]).abs().max() > 0
# 'off' state returns r exactly (val selection of the no-correction state); network inputs are clipped, prediction path is not
with torch.no_grad():
    for an in ('dyn', 'cand_mlp', 'agg_mlp', 'avg_full', 'fixed'):
        n = NETS[an]; n.off.fill_(True)
        assert torch.equal(n(A['Xn'], A['Rn'], A['Vn'], pi, m), rn), an
        n.off.fill_(False)
    big = A['Rn'].clone(); big[..., -32:] += 1e4                                          # huge reference: identity correction keeps it
    yi_big = CT('identity').to(dev)(A['Xn'], big, A['Vn'], pi, m)
    assert torch.allclose(yi_big - rn, (((pi * m)[..., None] * (A['Xn'][:, -32:][:, None] - big[..., -32:])).sum(1)).repeat(1, 3), rtol=1e-4, atol=1e-2)
# micro-batched gradient == full-batch gradient
n = CT('dyn').to(dev)
with torch.no_grad():
    for p in n.parameters():
        p.add_(torch.randn_like(p) * 0.02)
Y = A['Y']
lossf = lambda i: ((A['mq'][i, None] + A['sq'][i, None] * n(A['Xn'][i], A['Rn'][i], A['Vn'][i], pi[i], m[i]) - Y[i]) ** 2).mean()
n.zero_grad(); lossf(slice(0, 64)).backward(); g1 = [p.grad.clone() for p in n.parameters()]
n.zero_grad()
for i in range(0, 64, 16):
    (lossf(slice(i, i + 16)) * 16 / 64).backward()
assert all(torch.allclose(a_, p.grad, atol=1e-6, rtol=1e-4) for a_, p in zip(g1, n.parameters())), 'micro-batch gradient'
print('params', {a: sum(p.numel() for p in CT(a).parameters()) for a in ARMS})
print('all ct checks ok')
