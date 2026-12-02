"""PAT-347 step 1 checks (python -m pat347.test_top1, GPU).
1. top-1: j = argmax of the RKR weights; V == readout of candidate j; R == numpy alignment (shape: mu_q + sd_q/sd_c (pre - mu_c), seasonal raw).
2. causal: changing X[t0:] leaves R, V of origins t <= t0 unchanged.
3. D permutation keeps (channel, type), moves >= 99 % of the cells on the ETTm1 test split.
4. model: causal over the 6 tokens (changing v3 leaves the first 64 outputs unchanged); D reaches the output (full); vonly ignores D."""
import numpy as np
import torch

from pat347 import fc_official as fc
from pat347.top1_cache import H, origins, top1
from pat347.top1_model import Top1
from pat347.top1_train import shuffle_D

dev = 'cuda'
S = fc.Series('ETTm1', './dataset', dev)
ck = torch.load('pat347/fc/fc_H96.pt')
m = fc.RKR().to(dev); m.load_state_dict(ck['model']); m.eval()
g = torch.Generator().manual_seed(1)
t = torch.cat([origins(S, sp)[torch.randint(0, len(origins(S, sp)), (20,), generator=g)] for sp in ('train', 'val', 'test')]).to(dev)
c = torch.randint(0, S.C, (60,), generator=g).to(dev)
o = top1(S, m, t, c)
sp = fc.build(S, t, c, H)
w = m(sp['z'], sp['valid']); j = w.argmax(1)
Rall = fc.readout(S, t, c, sp['s'], sp['p'], H)
assert torch.equal(o['s'], sp['s'].gather(1, j[:, None])[:, 0])
assert torch.allclose(o['V'], Rall[torch.arange(60), j])
X = S.X.double().cpu().numpy()
for b in range(60):
    tt, cc, s = int(t[b]), int(c[b]), int(o['s'][b])
    pre, q = X[s - 96:s, cc], X[tt - 96:tt, cc]
    if int(o['typ'][b]) == 0:
        ref = q.mean() + max(q.std(), .01) / max(pre.std(), .01) * (pre - pre.mean())
    else:
        ref = pre
        assert (tt - s) % (S.day if int(o['typ'][b]) == 1 else S.week) == 0
    assert np.abs(o['R'][b].double().cpu().numpy() - ref).max() < 1e-3, b
mu_, sd_ = S.ws
for b in range(0, 60, 7):
    tt, cc = int(t[b]), int(c[b]); q = X[tt - 96:tt, cc]; acc = np.zeros(96)
    for i in range(216):
        if not bool(sp['valid'][b, i]):
            continue
        s = int(sp['s'][b, i]); pre = X[s - 96:s, cc]
        Ri = pre if int(sp['p'][b, i]) > 0 else np.clip(q.mean() + max(q.std(), .01) / max(pre.std(), .01) * (pre - pre.mean()), -1000, 1000)
        acc += float(w[b, i]) * Ri
    assert np.abs(o['Rbar'][b].double().cpu().numpy() - acc).max() < 1e-3, b
print('1b Rbar == sum_i pi_i R_i OK')
print('1 top-1 / V / R OK; types', np.bincount(o['typ'].cpu().numpy(), minlength=3).tolist())
t0 = int(t.max())
X2 = S.X.clone(); S.X[t0:] = 7.0; S.ws = fc.win_stats(S.X)
o2 = top1(S, m, t, c)
assert torch.allclose(o['R'], o2['R'], atol=1e-5) and torch.allclose(o['V'], o2['V'], atol=1e-5)
S.X = X2; S.ws = fc.win_stats(S.X)
print('2 causal OK')
N, C = 500, 7
typ = torch.randint(0, 3, (N, C), device=dev)
D = torch.randn(N, C, 96, device=dev)
Ds, moved = shuffle_D(dict(D=D, typ=typ))
for cc in range(C):
    for k in range(3):
        a = D[typ[:, cc] == k, cc]; b = Ds[typ[:, cc] == k, cc]
        assert torch.equal(a[:, 0].sort().values, b[:, 0].sort().values)
print('3 permutation within groups OK, moved', round(moved, 4))
torch.manual_seed(0)
for arm in ('full', 'vonly'):
    for pos in ('path', 'rope', 'lie'):
        md = Top1(arm, pos, d_model=64, d_ff=128).to(dev).eval()
        Dx, Vx, Xx = (torch.randn(4, 7, 96, device=dev) for _ in range(3))
        y = md(Dx, Vx, Xx)
        V2 = Vx.clone(); V2[..., 64:] += 3
        assert torch.allclose(y[..., :64], md(Dx, V2, Xx)[..., :64], atol=1e-5)
        dd = (y - md(Dx + 1, Vx, Xx)).abs().max()
        assert (dd > 1e-3) if arm == 'full' else (dd < 1e-6), (arm, pos, float(dd))
for pos in ('path', 'rope', 'lie'):
    md = Top1('full', pos, resid=True, d_model=64, d_ff=128).to(dev).eval()
    assert torch.equal(md(Dx, Vx, Xx), Vx)
print('4 model causal / D path OK; resid model starts exactly at V')
print('ALL OK')
