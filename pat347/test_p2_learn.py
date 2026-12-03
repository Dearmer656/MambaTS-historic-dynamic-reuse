"""CPU checks for pat347/p2_lorenz_learn.py and p2_common.py on a small Lorenz set (no gate files needed).
usage: python -m pat347.test_p2_learn"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import p2_lorenz_learn as L  # noqa: E402
from p2_common import library, nearest, queries, rk4, tangent  # noqa: E402

H = L.H
lib = library(10_000, 200)
z = dict(mu=lib[:10_000].mean(0), sd=lib[:10_000].std(0))
for sp, seed in (('train', 201), ('val', 202), ('test', 203)):
    X0, Xh, tid = queries(seed, 6, H)
    j = nearest(X0, lib[:10_000])
    a = np.stack([lib[j + h] for h in range(H + 1)], 1)
    z.update({f'{sp}_a': a, f'{sp}_d0': X0 - a[:, 0], f'{sp}_x': Xh, f'{sp}_tid': tid, f'{sp}_j': j})
# 1. queries layout: truth is the continuation of x0
X0, Xh, tid = queries(203, 6, H)
assert np.array_equal(rk4(X0), Xh[:, 0]) and tid[19] == 0 and tid[20] == 1
# 2. tangent: reference drift assert passes, J_h delta matches a finite difference of the flow for tiny delta
Jd, Js = tangent(z['test_a'][:, 0], z['test_d0'], H, ah=z['test_a'][:, 1:])
x, xm, e = z['test_a'][:, 0] + 1e-7 * z['test_d0'], z['test_a'][:, 0] - 1e-7 * z['test_d0'], None
for h in range(H):
    x, xm = rk4(x), rk4(xm)
fd = (x - xm) / 2e-7
assert np.allclose(fd, Jd[:, -1], rtol=1e-4, atol=1e-6 * np.abs(Jd[:, -1]).max()), np.abs(fd - Jd[:, -1]).max()
# 3. model checks
torch.manual_seed(0)
D = L.load('test', z)
s_d = float(np.sqrt((z['train_d0'] ** 2).mean()))
for kind in L.KINDS:
    m = L.Op(kind, s_d)
    with torch.no_grad():
        y0 = m(D['a'], D['d0'])
        if kind != 'path':
            assert torch.equal(y0, D['d0'][:, None].expand(-1, H, -1)), kind
        for p in m.net[-1].parameters():                                           # make the head non-trivial
            p.normal_(0, 0.3)
        y = m(D['a'], D['d0'])
        for k in (5, 20):                                                           # causality over the reference path
            a2 = D['a'].clone(); a2[:, k + 1:] += torch.randn_like(a2[:, k + 1:])
            y2 = m(a2, D['d0'])
            lim = k if kind == 'mlp' else k + 1                                     # mlp: dhat_h sees a_0..a_h; recursions a_0..a_{h-1}
            assert (y2 - y)[:, :lim].abs().max() == 0, f'{kind}: future reference leaked'
            assert (y2 - y)[:, lim:].abs().max() > 0, f'{kind}: reference not used'
        if kind == 'path':
            assert (y.norm(dim=-1) <= D['d0'].norm(dim=-1)[:, None] * (1 + 1e-5)).all(), 'PaTH must be non-expansive'
        if kind == 'lie':                                                          # one step equals expm of the free generator
            G = m.net(D['a'][:, 0]).view(-1, 3, 3).double()
            ref = (torch.linalg.matrix_exp(G) @ D['d0'].double()[..., None])[..., 0]
            assert torch.allclose(y[:, 0].double(), ref, atol=1e-5), 'lie step'
            st = dict(K=0.0, S=0.0, n=0); m(D['a'], D['d0'], st); assert st['n'] == len(D['d0']) * H
    print(kind, 'params', sum(p.numel() for p in m.parameters()), 'ok')
# 4. one short training run per kind (val improves or stays; best state restored)
for kind in L.KINDS:
    m, best, v0, curve = L.train(kind, 0, 1, z, lambda s: None)
    assert best <= v0 and np.isfinite(curve).all()
    assert abs(float(L.err(m, L.load('val', z))[1].mean()) - best) < 1e-6 * max(best, 1e-12) + 1e-12, 'best state not restored'
    print(kind, f'1 epoch: val {v0:.5f} -> {best:.5f}')
print('all checks ok')
