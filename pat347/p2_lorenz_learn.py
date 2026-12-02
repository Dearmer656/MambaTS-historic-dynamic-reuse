"""PAT-347 P2 gate 2 (run only if gate 1 passes): can a learned structured operator acting on the deviation recover the oracle gain?
Same Lorenz-63 data and natural-neighbour retrieval as gate 1 (pat347/p2_lorenz_oracle.py, N_lib = 1e5, test = the same 4000 queries).
Fixed before any gate-2 number was seen (2026-12-03):
  training pairs (library only): anchor i in the first 80% of the library, reference j = its nearest library state with |i - j| > 200;
     x0 = lib[i], a0 = lib[j], truth x_h = lib[i + h]; 20000 train anchors, 4000 val anchors (last 20%). Supervision: prediction only,
     loss = MSE of xhat_h = a_h + dhat_h against x_h over h = 1..100 (the gate-1 target range).
  models (dhat_0 = delta_0 = x0 - a0; MLPs: 2 hidden layers x 64, tanh):
     identity    dhat_h = delta_0                                          (no parameters)
     smap        dhat_h = M_h delta_0, M_h = ridge LS over the 20 nearest library neighbours of a0 (|.| > 200 apart): (a_n,h - a_h) on (a_n - a0)
     fixed       dhat_{h+1} = A dhat_h, one learned 3x3 A
     mlp_direct  dhat_{1..100} = MLP(a0, delta_0)                           (unstructured, one shot)
     mlp_step    dhat_{h+1} = dhat_h + MLP(a_h, dhat_h)                     (unstructured recurrent)
     dyn_linear  dhat_{h+1} = (I + M(a_h)) dhat_h, M = MLP -> 3x3 free       (capacity control for lie)
     lie         dhat_{h+1} = exp(G(a_h)) dhat_h, G = MLP -> gl(3)          (structured: one-step propagator ~ exp(dt Df(a_h)))
     path        dhat_{h+1} = (I - beta(a_h) w w^T) dhat_h, |w| = 1, beta in (0, 2)  (PaTH Householder transport, norm <= 1)
  training: Adam lr 1e-3, batch 256, 40 epochs, best val epoch kept; seeds 0, 1, 2.
  decision: transport has added value iff lie or path (a) recovers >= 50% of the oracle MSE gain over identity on the test target range
     (gain = 1 - MSE/MSE_identity, relative to the oracle's), and (b) beats every one of fixed, mlp_direct, mlp_step, dyn_linear and
     smap by >= 3% test MSE in all 3 seeds. Also reported: direction (cosine) and norm-ratio errors of dhat_h vs the true deviation.
usage: python -m pat347.p2_lorenz_learn"""
import json

import numpy as np
import torch
from torch import nn

SIG, RHO, BET, DT, SUB, HG = 10.0, 28.0, 8.0 / 3.0, 0.01, 10, 100


def f(x):
    return np.stack([SIG * (x[..., 1] - x[..., 0]), x[..., 0] * (RHO - x[..., 2]) - x[..., 1], x[..., 0] * x[..., 1] - BET * x[..., 2]], -1)


def rk4(x):
    h = DT / SUB
    for _ in range(SUB):
        k1 = f(x); k2 = f(x + h / 2 * k1); k3 = f(x + h / 2 * k2); k4 = f(x + h * k3)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def traj(x0, n):
    out = np.empty((n,) + x0.shape)
    x = x0
    for i in range(n):
        out[i] = x; x = rk4(x)
    return out


def start(rng, m):
    return traj(rng.normal(0, 1, (m, 3)) + np.array([0, 0, 25.0]), 5000)[-1]


def nearest(Q, cand, excl_idx=None, k=1, excl=200):
    out = np.empty((len(Q), k), dtype=np.int64)
    for i in range(0, len(Q), 500):
        d = ((Q[i:i + 500, None, :] - cand[None]) ** 2).sum(-1)
        if excl_idx is not None:
            ii = excl_idx[i:i + 500, None]
            d[np.abs(np.arange(len(cand))[None] - ii) <= excl] = np.inf
        out[i:i + 500] = np.argpartition(d, k, axis=1)[:, :k] if k > 1 else d.argmin(1)[:, None]
    return out


# ---- data (identical generation to gate 1) ----
rng = np.random.default_rng(0)
T = traj(start(rng, 200), 50 * 19 + 200 + 1)
q_idx = np.arange(20) * 50
X0 = T[q_idx].transpose(1, 0, 2).reshape(-1, 3)
Xh = np.stack([T[q_idx + h] for h in range(1, HG + 1)], 0).transpose(2, 1, 0, 3).reshape(-1, HG, 3)
N = 100_000
lib = traj(start(np.random.default_rng(1), 1), N + 200)[:, 0]
cand = lib[:N]
nn_te = nearest(X0, cand)[:, 0]
rng2 = np.random.default_rng(2)
tr_i = rng2.choice(np.arange(int(0.8 * N) - HG), 20000, replace=False)
va_i = rng2.choice(np.arange(int(0.8 * N), N - HG), 4000, replace=False)
nn_tr = nearest(cand[tr_i], cand[:N - HG], tr_i)[:, 0]
nn_va = nearest(cand[va_i], cand[:N - HG], va_i)[:, 0]


def pack(x0, j, xh):
    a = np.stack([lib[j + h] for h in range(0, HG + 1)], 1)                    # a_0..a_H [Q, H+1, 3]
    return dict(a=torch.tensor(a, dtype=torch.float32), d0=torch.tensor(x0 - lib[j], dtype=torch.float32),
                x=torch.tensor(xh, dtype=torch.float32), j=j)


TR = pack(cand[tr_i], nn_tr, np.stack([lib[tr_i + h] for h in range(1, HG + 1)], 1))
VA = pack(cand[va_i], nn_va, np.stack([lib[va_i + h] for h in range(1, HG + 1)], 1))
TE = pack(X0, nn_te, Xh)
SC = torch.tensor(lib.std(0), dtype=torch.float32)                           # input scaling for the MLPs (states)
print(f'median |delta0| train {TR["d0"].norm(dim=1).median():.4f} val {VA["d0"].norm(dim=1).median():.4f} test {TE["d0"].norm(dim=1).median():.4f}',
      flush=True)
o = json.load(open('pat347/p2/lorenz_oracle.json'))['100000_se_h1-100']


def smap(D, k=20, lam=1e-6):
    a0 = lib[D['j']]
    nb = nearest(a0, cand[:N - HG], D['j'], k=k)
    dX = cand[nb] - a0[:, None]                                                 # [Q, k, 3]
    out = np.empty((len(a0), HG, 3))
    for h in range(1, HG + 1):
        dY = lib[nb + h] - lib[D['j'] + h][:, None]
        A = dX.transpose(0, 2, 1) @ dX + lam * np.eye(3)
        M = np.linalg.solve(A, dX.transpose(0, 2, 1) @ dY).transpose(0, 2, 1)   # dY ~ M dX
        out[:, h - 1] = (M @ D['d0'].numpy()[..., None].astype(np.float64))[..., 0]
    return torch.tensor(out, dtype=torch.float32)


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, o))


class Op(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == 'fixed':
            self.A = nn.Parameter(torch.eye(3))
        elif kind == 'mlp_direct':
            self.net = mlp(6, 3 * HG)
        elif kind == 'mlp_step':
            self.net = mlp(6, 3)
        elif kind in ('dyn_linear', 'lie'):
            self.net = mlp(3, 9)
        elif kind == 'path':
            self.net = mlp(3, 4)
        if hasattr(self, 'net'):
            nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, a, d0):
        if self.kind == 'mlp_direct':
            return d0[:, None] + self.net(torch.cat([a[:, 0] / SC, d0], 1)).view(-1, HG, 3)
        d, out = d0, []
        for h in range(HG):
            ah = a[:, h] / SC
            if self.kind == 'fixed':
                d = d @ self.A.T
            elif self.kind == 'mlp_step':
                d = d + self.net(torch.cat([ah, d], 1))
            elif self.kind == 'dyn_linear':
                d = d + (self.net(ah).view(-1, 3, 3) @ d[..., None])[..., 0]
            elif self.kind == 'lie':
                d = (torch.linalg.matrix_exp(self.net(ah).view(-1, 3, 3)) @ d[..., None])[..., 0]
            elif self.kind == 'path':
                z = self.net(ah)
                w = nn.functional.normalize(z[:, :3] + torch.tensor([1.0, 0, 0]), dim=1)
                beta = 2 * torch.sigmoid(z[:, 3] - 6.0)                         # starts near identity (beta ~ 0.005)
                d = d - beta[:, None] * w * (w * d).sum(1, keepdim=True)
            out.append(d)
        return torch.stack(out, 1)


def mse(dh, D):
    return ((D['a'][:, 1:] + dh - D['x']) ** 2).mean((1, 2))


def train(kind, seed):
    torch.manual_seed(seed)
    m = Op(kind)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    best, state = float('inf'), None
    for ep in range(40):
        perm = torch.randperm(len(TR['d0']), generator=g)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            loss = mse(m(TR['a'][b], TR['d0'][b]), {k: v[b] for k, v in TR.items() if k != 'j'}).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 10.0); opt.step()
        with torch.no_grad():
            v = float(mse(m(VA['a'], VA['d0']), VA).mean())
        if v < best:
            best, state = v, {k: t.clone() for k, t in m.state_dict().items()}
    m.load_state_dict(state)
    return m, best


torch.set_num_threads(8)
res = {}
with torch.no_grad():
    res['identity'] = {s: mse(TE['d0'][:, None].expand(-1, HG, -1), TE) for s in range(3)}
    sm = smap(TE)
    res['smap'] = {s: mse(sm, TE) for s in range(3)}
ident = float(res['identity'][0].mean())
assert abs(ident - o['P1']) / o['P1'] < 1e-4, (ident, o['P1'])   # same data as gate 1
print(f'identity test MSE {ident:.5f} (gate-1 P1 {o["P1"]:.5f}, oracle P2 {o["P2"]:.5f}) | smap {float(res["smap"][0].mean()):.5f}', flush=True)
dirs = {}
for kind in ('fixed', 'mlp_direct', 'mlp_step', 'dyn_linear', 'lie', 'path'):
    res[kind] = {}
    for s in range(3):
        m, bv = train(kind, s)
        with torch.no_grad():
            dh = m(TE['a'], TE['d0'])
            res[kind][s] = mse(dh, TE)
            true_d = TE['x'] - TE['a'][:, 1:]
            cos = nn.functional.cosine_similarity(dh, true_d, dim=-1).mean().item()
            nr = (dh.norm(dim=-1) / true_d.norm(dim=-1)).median().item()
        dirs[f'{kind}_{s}'] = (cos, nr)
        print(f'{kind:10s} seed {s}: params {sum(p.numel() for p in m.parameters())} val {bv:.5f} test {float(res[kind][s].mean()):.5f} | '
              f'cos(dhat, delta) {cos:.3f} median |dhat|/|delta| {nr:.3f}', flush=True)
orac_gain = 1 - o['P2'] / ident
print(f'\noracle gain over identity (test, h1-100): {100 * orac_gain:.1f}%')
summ = {}
for kind in res:
    t = [float(res[kind][s].mean()) for s in range(3)]
    summ[kind] = t
    print(f'{kind:10s} test MSE seeds {[round(x, 5) for x in t]} | gain over identity {[round(100 * (1 - x / ident), 1) for x in t]}% | '
          f'share of oracle gain {[round((1 - x / ident) / orac_gain, 2) for x in t]}')
for k in ('lie', 'path'):
    rec = all((1 - summ[k][s] / ident) / orac_gain >= 0.5 for s in range(3))
    beat = all(summ[k][s] <= 0.97 * summ[c][s] for c in ('fixed', 'mlp_direct', 'mlp_step', 'dyn_linear', 'smap') for s in range(3))
    print(f'DECISION {k}: recovers >= 50% of oracle gain in all seeds {rec}; beats every control by >= 3% in all seeds {beat} -> {"PASS" if rec and beat else "FAIL"}')
json.dump(dict(summ=summ, dirs=dirs, ident=ident, oracle=o), open('pat347/p2/lorenz_learn.json', 'w'), indent=1)
