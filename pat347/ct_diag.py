"""PAT-347 ct smoke diagnostic (train / val only, no test): magnitudes of the query-normalised candidate arrays and delta_0.
usage: python -m pat347.ct_diag DATASET"""
import sys

import numpy as np
import torch

from pat347 import ct_data as cd
from pat347 import fc_official as fc

dev, H = 'cuda', 96
ds = sys.argv[1]
S = fc.Series(ds, './dataset', dev)
rkr, _ = cd.load_rkr(H, dev)
pt = cd.ptype(S, dev)
for sp, o in (('train', cd.origins(S, 'train', H)[:3000]), ('val', cd.origins(S, 'val', H)[:500])):
    M = cd.meta_split(S, rkr, o, H)
    stats = {k: [] for k in ('maxR', 'maxV', 'd0', 'wd0', 'sq', 'pimax', 'ident_gain', 'r_mse', 'id_mse')}
    for i in range(0, len(M['t']), 2048):
        idx = torch.arange(i, min(len(M['t']), i + 2048))
        t, c, s = M['t'][idx].to(dev), M['c'][idx].to(dev), M['s'][idx].to(dev).long()
        pi, m = M['pi'][idx].to(dev), M['m'][idx].to(dev)
        A = cd.arrays(S, t, c, s, H, pt)
        d0 = (A['Xn'][:, -32:][:, None] - A['Rn'][..., -32:]).norm(dim=-1) / 32 ** 0.5         # rms per candidate
        w = pi * m
        stats['maxR'].append(A['Rn'].abs().amax(-1).cpu()); stats['maxV'].append(A['Vn'].abs().amax(-1).cpu())
        stats['d0'].append(d0.cpu()); stats['wd0'].append((w * d0).sum(1).cpu()); stats['sq'].append(A['sq'].cpu())
        stats['pimax'].append(pi.max(1).values.cpu())
        rn = (pi[..., None] * A['Vn']).sum(1)
        corr = (w[..., None] * (A['Xn'][:, -32:][:, None] - A['Rn'][..., -32:])).sum(1).repeat(1, 3)
        Y = (A['Y'] - A['mq'][:, None]) / A['sq'][:, None]
        stats['r_mse'].append((((rn - Y) * A['sq'][:, None]) ** 2).mean(1).cpu())
        stats['id_mse'].append((((rn + corr - Y) * A['sq'][:, None]) ** 2).mean(1).cpu())
    st = {k: torch.cat(v).numpy() for k, v in stats.items()}
    q = [.5, .9, .99, .999, 1]
    print(f'== {ds} {sp}: {len(st["sq"])} queries')
    for k in ('maxR', 'maxV', 'd0'):
        print(f'  per-candidate {k} quantiles 50/90/99/99.9/max: {np.round(np.quantile(st[k], q), 3).tolist()}')
    for k in ('wd0', 'sq', 'pimax'):
        print(f'  per-query {k} quantiles: {np.round(np.quantile(st[k], q), 4).tolist()}')
    print(f'  query sd at the 0.01 floor: {100 * (st["sq"] <= 0.0100001).mean():.2f}% | candidates with |R|>50: {100 * (st["maxR"] > 50).mean():.3f}%, |V|>50: {100 * (st["maxV"] > 50).mean():.3f}%')
    print(f'  MSE r {st["r_mse"].mean():.5f} identity {st["id_mse"].mean():.5f} | identity worse than r in {100 * (st["id_mse"] > st["r_mse"]).mean():.1f}% of queries; '
          f'top-1% queries hold {100 * np.sort(st["id_mse"])[::-1][:len(st["id_mse"]) // 100].sum() / st["id_mse"].sum():.1f}% of identity SSE')
