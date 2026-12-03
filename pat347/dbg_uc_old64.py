"""debug: why d1_old64 differences are exactly zero for many Traffic matched pairs (train event sample)."""
import torch
from pat347 import ct_data as cd, fc_official as fc, uc
dev = 'cpu'
S = fc.Series('traffic', './dataset', dev); rkr, _ = cd.load_rkr(96, dev); pt = cd.ptype(S, dev)
o = cd.origins(S, 'val', 96)
_, fv, _ = uc.traffic_flags(S, o)
oi, c = torch.nonzero(fv['local'], as_tuple=True)
sel = torch.randperm(len(oi), generator=torch.Generator().manual_seed(0))[:64]
t, c = o[oi[sel]], c[sel]
bb = uc.batch(S, rkr, t, c, pt, 6)
f, vs = bb['f']['d1_old64'], bb['vs']
print('valid shape frac', float(vs.float().mean()))
print('d1_old64 == 0 among valid', float((f[vs] == 0).float().mean()), '| d1_full == 0', float((bb['f']['d1_full'][vs] == 0).float().mean()))
kq = torch.arange(-96, 0)
X = S.X[t[:, None] + kq, c[:, None]]
print('query old64 diff-norm zero frac', float((X[:, :64].diff(dim=-1).norm(dim=-1) <= 1e-6).float().mean()))
s = bb['b']['s'][:, 16:]
P = S.X[s[..., None] + kq, c[:, None, None]]
print('cand old64 diff-norm zero frac (valid)', float((P[..., :64].diff(dim=-1).norm(dim=-1) <= 1e-6)[vs].float().mean()))
u = [len(torch.unique(f[i][vs[i]])) for i in range(len(t))]
print('unique d1_old64 values per query (of ~200):', u[:20])
print('unique s per query:', [len(torch.unique(s[i][vs[i]])) for i in range(8)])
i = 12
Pi = P[i, :, :64]
eq = (Pi[:, None] == Pi[None]).all(-1).float().sum() - len(Pi)
print('query 12: identical old64 prefix pairs', int(eq) // 2, '| identical full 96 prefix pairs', int(((P[i][:, None] == P[i][None]).all(-1).float().sum() - len(Pi)) // 2))
d = (P[i, :, :64].diff(dim=-1)); dn = d / d.norm(dim=-1, keepdim=True)
same_dir = ((dn[:, None] - dn[None]).abs().max(-1).values < 1e-6).float().sum() - len(Pi)
print('query 12: pairs with identical old64 difference direction (affine copies)', int(same_dir) // 2)
ss = s[i].sort().values; print('sorted s sample', ss[:10].tolist(), 'day', S.day)
k = torch.nonzero(((dn[:, None] - dn[None]).abs().max(-1).values < 1e-6) & ~torch.eye(200, dtype=torch.bool))[:3]
for a, b in k.tolist():
    print('pair s', int(s[i, a]), int(s[i, b]), 'lag diff', int(s[i, a] - s[i, b]), 'raw equal', bool((P[i, a, :64] == P[i, b, :64]).all()))
