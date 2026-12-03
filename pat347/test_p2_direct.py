"""CPU checks for pat347/p2_direct.py (run from the repo root): persistence start, query x0, bank-window alignment."""
import sys, numpy as np, torch
sys.path.insert(0, 'pat347')
import p2_direct as P, p2_lorenz_learn as L
from p2_common import library, rk4
z = np.load(L.DATA)
for k in P.DIRECT:
    m = P.Direct(k, z['mu'], z['sd'])
    x0 = torch.tensor(z['val_a'][:50, 0] + z['val_d0'][:50], dtype=torch.float32)
    y = m(x0); assert y.shape == (50, P.H, 3) and torch.equal(y, x0[:, None].expand(-1, P.H, -1)), k
    print(k, 'params', sum(p.numel() for p in m.parameters() if p.requires_grad))
# query x0 = a0 + d0 equals regenerated query states; truth is the continuation of x0
x0 = z['test_a'][:, 0] + z['test_d0']; assert np.abs(rk4(x0) - z['test_x'][:, 0]).max() < 1e-9
D = P.direct_data(z, 'train', bank=True); lib = library(P.N_LIB, 200)
assert len(D['x0']) == 20000 + P.N_LIB
i = 20000 + 12345; assert np.allclose(D['x'][i].numpy(), lib[12345 + 1:12345 + 1 + P.H], atol=1e-5) and np.allclose(D['x0'][i].numpy(), lib[12345], atol=1e-5)
print('ok')
