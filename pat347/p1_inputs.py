"""PAT-347 P1: is the residual bottleneck the input information? Small models on frozen retrieval caches (ETTm1), no attention.
Plan: Linear comment 2ea27f7e. Criteria fixed before any P1 number was seen (2026-12-03), H96 decides, H336 reported:
  inputs (all scaled with the current window's mu, sigma: X~=(X-mu)/s, Rbar~=(Rbar-mu)/s, D~=D/s, r~=(r-mu)/s, so X~ = D~ + Rbar~):
    XR = (X~, r~), DR = (D~, r~), DRbR = (D~, Rbar~, r~), XRbR = (X~, Rbar~, r~) [information-equivalent to DRbR], R = (r~) only.
  target: correction c~ with yhat = r + s * c~; loss = MSE on the global-standardized scale (rows weighted by s^2), as the Timer-XL arms.
  models (shared over channels, one row per (origin, channel)):
    ridge: closed form with unpenalised intercept, lambda from a fixed grid chosen on val.
    MLP: zero-padded input (2 x 96 + H) -> 512 -> 512 -> H (GELU, dropout 0.1, last layer zero-init = starts at r), Adam, batch 512 rows,
         30 epochs, patience 5 on val; grid lr {1e-3, 3e-4} x wd {0, 1e-4} chosen on val; seed 2021. Same budget for every input.
  decisions (moving-block bootstrap over test origins, block = H, 2000 resamples):
    a. Rbar helps: DRbR < DR with CI < 0 for both ridge and MLP -> fix the input representation first.
    b. small model suffices: MLP (input chosen on val) test MSE <= 1.005 x Timer-XL D+RoPE (0.27128) -> no evidence complex transport is needed.
    c. differencing itself: DRbR vs XRbR (MLP), reported.
    d. no held-out gain: XR, DR, DRbR all fail to beat r (CI) for both models -> pause new attention in this setting.
usage: python -m pat347.p1_inputs [H]"""
import json
import sys

import numpy as np
import torch
from torch import nn

from pat347.boot import fmt, rel

H = int(sys.argv[1]) if len(sys.argv) > 1 else 96
NPZ = 'pat347/top1/ETTm1_top1.npz' if H == 96 else f'pat347/top1/ETTm1_top1_H{H}.npz'
SETS = {'R': ('r',), 'XR': ('X', 'r'), 'DR': ('D', 'r'), 'DRbR': ('D', 'Rb', 'r'), 'XRbR': ('X', 'Rb', 'r')}
dev = 'cuda'
torch.manual_seed(2021)


def split(s):
    z = np.load(NPZ)
    X, Y, r, Rb = (torch.as_tensor(z[f'{s}_{k}']).to(dev) for k in ('X', 'Y', 'r', 'Rbar'))
    N, C, L = X.shape
    mu = X.mean(-1, keepdim=True)
    sd = torch.sqrt(X.var(-1, keepdim=True, unbiased=False) + 1e-5)
    f = {'X': (X - mu) / sd, 'D': (X - Rb) / sd, 'Rb': (Rb - mu) / sd, 'r': (r - mu) / sd}
    return dict(f={k: v.reshape(N * C, -1) for k, v in f.items()}, tgt=((Y - r) / sd).reshape(N * C, -1), w=(sd ** 2).reshape(N * C, 1),
                N=N, C=C, r=r, Y=Y, sd=sd)


def feats(g, name):
    F = torch.cat([g['f'][k] for k in SETS[name]], 1)
    return F


def po_mse(g, c):                                                            # per-origin MSE on the global scale
    yh = g['r'] + g['sd'] * c.reshape(g['N'], g['C'], -1)
    return ((yh - g['Y']) ** 2).mean((1, 2)).cpu().numpy()


def ridge(tr, va, name):
    F = feats(tr, name).double(); F1 = torch.cat([F, torch.ones(len(F), 1, device=dev, dtype=F.dtype)], 1)
    w = tr['w'].double()
    A = F1.T @ (F1 * w); b = F1.T @ (tr['tgt'].double() * w)
    scale = torch.trace(A[:-1, :-1]) / F.shape[1]
    best = None
    for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
        Rg = torch.eye(A.shape[0], device=dev, dtype=A.dtype) * lam * scale; Rg[-1, -1] = 0
        W = torch.linalg.solve(A + Rg, b)
        Fv = torch.cat([feats(va, name).double(), torch.ones(va['N'] * va['C'], 1, device=dev, dtype=A.dtype)], 1)
        v = po_mse(va, (Fv @ W).float()).mean()
        if best is None or v < best[0]:
            best = (v, lam, W)
    return best


def predict_ridge(g, name, W):
    F = torch.cat([feats(g, name).double(), torch.ones(g['N'] * g['C'], 1, device=dev, dtype=torch.float64)], 1)
    return (F @ W).float()


class MLP(nn.Module):
    def __init__(self, din, H):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, H))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


def pad(F, L):                                                                # every input zero-padded to the widest set (D, Rbar, r): 2 x 96 + H
    return torch.cat([F, torch.zeros(len(F), 2 * L + H - F.shape[1], device=dev)], 1)


@torch.no_grad()
def mlp_pred(m, g, name, L):
    m.eval()
    F = pad(feats(g, name), L)
    return torch.cat([m(F[i:i + 65536]) for i in range(0, len(F), 65536)])


def mlp(tr, va, name, L):
    best = None
    for lr in (1e-3, 3e-4):
        for wd in (0.0, 1e-4):
            torch.manual_seed(2021)
            m = MLP(2 * L + H, tr['tgt'].shape[1]).to(dev)
            opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
            F = pad(feats(tr, name), L)
            gen = torch.Generator(device='cpu').manual_seed(2021)
            bv, bad, state = float('inf'), 0, None
            for ep in range(30):
                m.train()
                perm = torch.randperm(len(F), generator=gen).to(dev)
                for i in range(0, len(F), 512):
                    b = perm[i:i + 512]
                    loss = (((m(F[b]) - tr['tgt'][b]) ** 2) * tr['w'][b]).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                v = po_mse(va, mlp_pred(m, va, name, L)).mean()
                if v < bv:
                    bv, bad, state = v, 0, {k: t.clone() for k, t in m.state_dict().items()}
                else:
                    bad += 1
                    if bad >= 5:
                        break
            print(f'  mlp {name} lr {lr} wd {wd}: best val {bv:.5f} (stopped ep {ep + 1})', flush=True)
            if best is None or bv < best[0]:
                m.load_state_dict(state)
                best = (bv, (lr, wd), m)
    return best


tr, va, te = split('train'), split('val'), split('test')
L = tr['f']['X'].shape[1]
res, sel = {'r': po_mse(te, torch.zeros_like(te['tgt']))}, {}
print(f'H{H} ETTm1 train {tr["N"]} val {va["N"]} test {te["N"]} origins x {tr["C"]} | test r {res["r"].mean():.5f}', flush=True)
for name in SETS:
    v, lam, W = ridge(tr, va, name)
    res[f'ridge_{name}'] = po_mse(te, predict_ridge(te, name, W)); sel[f'ridge_{name}'] = dict(val=float(v), lam=lam)
    v, hp, m = mlp(tr, va, name, L)
    res[f'mlp_{name}'] = po_mse(te, mlp_pred(m, te, name, L)); sel[f'mlp_{name}'] = dict(val=float(v), lr=hp[0], wd=hp[1])
    print(f'{name}: ridge val {sel[f"ridge_{name}"]["val"]:.5f} test {res[f"ridge_{name}"].mean():.5f} | '
          f'mlp val {v:.5f} test {res[f"mlp_{name}"].mean():.5f}', flush=True)
run = 'pat347/top1/out' if H == 96 else f'pat347/top1/out_ETTm1_H{H}'
for tag in ('r_full_rope', 'rx_full_rope', 'r_vonly_rope'):
    o = np.load(f'{run}/{tag}.npz')
    assert np.allclose(o['r'], res['r'], rtol=1e-4, atol=1e-7)
    res[f'txl_{tag}'] = o['model']
np.savez(f'pat347/p1/ETTm1_H{H}.npz', **res)
json.dump(sel, open(f'pat347/p1/ETTm1_H{H}_sel.json', 'w'), indent=1)
print(f'\n== H{H} test MSE and vs r / vs Timer-XL D+RoPE (block bootstrap, block {H})')
for k, v in res.items():
    print(f'{k:18s} {v.mean():.5f} | vs r {fmt(rel(v, res["r"], H))} | vs TXL-D+RoPE {fmt(rel(v, res["txl_r_full_rope"], H))}')
for mdl in ('ridge', 'mlp'):
    print(f'a. {mdl} DRbR vs DR {fmt(rel(res[f"{mdl}_DRbR"], res[f"{mdl}_DR"], H))}; c. DRbR vs XRbR {fmt(rel(res[f"{mdl}_DRbR"], res[f"{mdl}_XRbR"], H))}; '
          f'DR vs XR {fmt(rel(res[f"{mdl}_DR"], res[f"{mdl}_XR"], H))}')
best = min((k for k in sel if k.startswith('mlp_') and k != 'mlp_R'), key=lambda k: sel[k]['val'])
print(f'b. MLP chosen on val: {best} test {res[best].mean():.5f} vs 1.005 x TXL D+RoPE {1.005 * res["txl_r_full_rope"].mean():.5f}')
