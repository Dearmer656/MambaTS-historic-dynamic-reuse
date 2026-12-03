"""PAT-347 rr (path reranking) GPU invariants: fixed-shape-mass reweighting, lambda = 0, causality, affine invariance of d1,
masking of invalid candidates, derivative vs finite differences. usage: python -m pat347.test_rr"""
import math

import torch

from pat347 import ct_data as cd
from pat347 import fc_official as fc
from pat347 import rr

dev, H = 'cuda', 96
torch.manual_seed(0)

# 1. reweight_shape on synthetic weights
B, NC = 64, cd.NC
valid = torch.rand(B, NC, device=dev) > 0.2
valid[0, rr.NSE:] = False                                      # no valid shape candidate
l = torch.randn(B, NC, device=dev).masked_fill(~valid, -math.inf)
pi = torch.softmax(l, -1)
sc = l[:, rr.NSE:] + 0.7 * torch.randn(B, NC - rr.NSE, device=dev)
p = rr.reweight_shape(pi, sc, valid)
assert torch.equal(p[:, :rr.NSE], pi[:, :rr.NSE]), 'seasonal weights changed'
assert torch.allclose(p.sum(1), torch.ones(B, device=dev), atol=1e-6), 'weights do not sum to 1'
assert bool((p[~valid] == 0).all()), 'invalid candidate weight'
assert torch.allclose(p[:, rr.NSE:].sum(1), pi[:, rr.NSE:].sum(1), atol=1e-6), 'shape mass changed'
assert torch.equal(p[0], pi[0]), 'M = 0 / no valid shape must be unchanged'
p0 = rr.reweight_shape(pi, l[:, rr.NSE:], valid)
assert torch.allclose(p0, pi, atol=1e-6), float((p0 - pi).abs().max())
pi2 = pi.clone(); pi2[1, rr.NSE:] = 0; pi2[1, :rr.NSE] = pi2[1, :rr.NSE] / pi2[1, :rr.NSE].sum()
assert torch.equal(rr.reweight_shape(pi2, sc, valid)[1], pi2[1]), 'M = 0 changed weights'
print('reweight ok')

rkr, _ = cd.load_rkr(H, dev)
for ds in ('weather', 'ETTm1', 'traffic'):
    S = fc.Series(ds, './dataset', dev)
    pt = cd.ptype(S, dev)
    b_ = S.b
    ts = [fc.LQ + S.week, b_[0] - H, b_[0], b_[1] - H, b_[1], b_[2] - H]
    cs = torch.arange(min(S.C, 8), device=dev)
    for t in ts:
        tq = torch.full((len(cs),), t, device=dev, dtype=torch.long)
        b0 = rr.batch(S, rkr, tq, cs, pt)
        # lambda = 0 / null configs reproduce r == fc.memory_forecast
        r = (b0['pi'][..., None] * b0['V']).sum(1)
        rf = fc.memory_forecast(S, rkr, tq, cs, H)
        assert float((r - rf).abs().max()) < 1e-4
        units = {k: 1.3 for k in rr.FEATS}
        cf = rr.configs(units, 0.9)
        nul = [ci for ci, x in enumerate(cf) if ci == 0 or cf[ci - 1][0] != x[0]]
        for ci, (arm, v, fn) in enumerate(cf):
            pp = fn(b0)
            assert bool((pp[~b0['valid']] == 0).all()), (arm, v, 'invalid weight')
            assert torch.allclose(pp.sum(1), torch.ones(len(cs), device=dev), atol=1e-5), (arm, v)
            y = (pp[..., None] * b0['V']).sum(1)
            if ci in nul:
                assert float((y - r).abs().max()) < 1e-4, (arm, float((y - r).abs().max()))
        # invalid shape candidates have zero features
        vs = b0['valid'][:, rr.NSE:]
        for k in rr.FEATS:
            assert bool((b0['f'][k][~vs] == 0).all()) and bool(b0['f'][k].isfinite().all()), k
        # d1 positive-affine invariance: = cosine on the query-scale R' (where no clip)
        A = cd.arrays(S, tq, cs, b0['s'], H, pt)
        d1R, _, _ = rr.cosv(A['Xn'].diff(dim=-1)[:, None], A['Rn'][:, rr.NSE:].diff(dim=-1))
        ok = vs & ~b0['clip']
        assert torch.allclose(d1R[ok], b0['f']['d1'][ok], atol=2e-4), float((d1R[ok] - b0['f']['d1'][ok]).abs().max())
        # causality: perturb X[t:] (all channels); everything but Y / E unchanged
        X0 = S.X.clone()
        S.X[t:] = S.X[t:] + torch.randn_like(S.X[t:])
        S.ws = fc.win_stats(S.X)
        b1 = rr.batch(S, rkr, tq, cs, pt)
        S.X.copy_(X0); S.ws = fc.win_stats(S.X)
        for k in ('l', 'pi', 'V', 'cs', 'e', 'flat', 'clip'):
            assert torch.equal(b0[k].nan_to_num(), b1[k].nan_to_num()) or torch.allclose(b0[k].float().nan_to_num(), b1[k].float().nan_to_num(), atol=1e-6), (ds, t, k)
        assert torch.equal(b0['s'], b1['s']) and torch.equal(b0['valid'], b1['valid'])
        for k in rr.FEATS:
            assert torch.allclose(b0['f'][k], b1['f'][k], atol=1e-6), (ds, t, k)
        if t + H <= len(S.X) and t < len(S.X):
            assert not torch.equal(b0['Y'], b1['Y']), 'perturbation did not reach Y'
        # derivative vs central finite difference (fixed M, lam in raw feature units)
        for k in rr.FEATS:
            f = b0['f'][k]
            def mse(lam):
                pp = rr.reweight_shape(b0['pi'], b0['l'][:, rr.NSE:] + lam * f, b0['valid'])
                return ((pp[..., None].double() * b0['V'].double()).sum(1) - b0['Y'].double()).square().mean(1)
            eps = 1e-3
            fd = (mse(eps) - mse(-eps)) / (2 * eps)
            an = rr.deriv(b0, f).double()
            assert torch.allclose(an, fd, rtol=2e-2, atol=1e-4), (ds, t, k, float((an - fd).abs().max()))
    print(f'{ds}: lambda=0, masking, affine invariance, causality, derivative ok at t={ts}')
print('ALL OK')
