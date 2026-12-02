"""PAT-347 step 1 (ETTm1, L = L_D = H = 96): cache the FreshCast top-1 candidate of every (origin, channel).
Frozen trained RKR (pat347/fc/fc_H96.pt). j = argmax of the RKR weights over the 216 candidates.
  X  = x[t-96:t]           current window
  R  = candidate prefix x[s-96:s] put on the query scale with the candidate's own readout rule:
       shape analog -> mu_q + sd_q / sd_c (x[s-96:s] - mu_c) (same mu_c, sd_c, floors and clip as its continuation readout);
       seasonal analog -> raw values
  V  = readout(s_j) (96 steps, FreshCast continuation readout);  Y = x[t:t+96];  D = X - R is formed in the model
  typ = 0 shape / 1 daily / 2 weekly;  r = full FreshCast r (216-candidate mix, reference only)
Origins: train t in [LQ + week, n_train - H] (as RKR training), val = every validation origin, test = S.test_origins(H).
usage: python -m pat347.top1_cache DATASET OUT_NPZ [TRAIN_STRIDE] [H]   (Traffic: stride 4 on train origins, memory; H default 96,
       RKR checkpoint pat347/fc/fc_H{H}.pt; the matched window X, R, Rbar stay 96 steps, V / r / Y are H steps)"""
import os
import sys
import time

import numpy as np
import torch

from pat347 import fc_official as fc

H = 96


@torch.no_grad()
def top1(S, model, t, c):
    sp = fc.build(S, t, c, H)
    Rall = fc.readout(S, t, c, sp['s'], sp['p'], H)                              # B 216 H
    w = model(sp['z'], sp['valid'])
    j = w.argmax(1)
    s = sp['s'].gather(1, j[:, None])[:, 0]
    p = sp['p'].gather(1, j[:, None])[:, 0]
    V = Rall[torch.arange(len(t)), j]
    r = (w[..., None] * Rall).sum(1)
    mu, sd = S.ws
    kq = torch.arange(-fc.LQ, 0, device=S.X.device)
    pre = S.X[s[:, None] + kq, c[:, None]]
    mq, sq = mu[t, c][:, None], sd[t, c].clamp_min(fc.SD_FLOOR)[:, None]
    mc, sc = mu[s, c][:, None], sd[s, c].clamp_min(fc.SD_FLOOR)[:, None]
    R = torch.where(p[:, None] > 0, pre, (mq + sq / sc * (pre - mc)).clamp(-fc.CLIP, fc.CLIP))
    typ = torch.where(p == 0, 0, torch.where(p == S.day, 1, 2))
    # Rbar = sum_i pi_i R_i: every candidate's prefix on the query scale (same rule as R), weighted like r
    sa, pa = sp['s'], sp['p']
    preA = S.X[sa[..., None] + kq, c[:, None, None]]                             # B 216 96
    mcA, scA = mu[sa, c[:, None]][..., None], sd[sa, c[:, None]].clamp_min(fc.SD_FLOOR)[..., None]
    RA = torch.where(pa[..., None] > 0, preA, (mq[:, None] + sq[:, None] / scA * (preA - mcA)).clamp(-fc.CLIP, fc.CLIP))
    Rbar = (w[..., None] * RA).sum(1)
    return dict(s=s, typ=typ, R=R, V=V, r=r, Rbar=Rbar, wmax=w.max(1).values)


def origins(S, split, stride=1):
    if split == 'train':
        return torch.arange(fc.LQ + S.week, S.b[0] - H + 1, stride)
    if split == 'val':
        return torch.arange(S.b[0], S.b[1] - H + 1)
    return S.test_origins(H)


def cache(name, out, stride=1, dev='cuda', bs=256):
    t0 = time.time()
    S = fc.Series(name, './dataset', dev)
    ck = torch.load(f'pat347/fc/fc_H{H}.pt')
    model = fc.RKR().to(dev); model.load_state_dict(ck['model']); model.eval()
    kq, kh = torch.arange(-fc.LQ, 0, device=dev), torch.arange(H, device=dev)
    res = {}
    for split in ('train', 'val', 'test'):
        o = origins(S, split, stride if split == 'train' else 1).to(dev)
        tt, cc = torch.meshgrid(o, torch.arange(S.C, device=dev), indexing='ij')
        tt, cc = tt.reshape(-1), cc.reshape(-1)
        parts = []
        for i in range(0, len(tt), bs):                                         # results moved to CPU per chunk (Traffic: millions of queries)
            q = top1(S, model, tt[i:i + bs], cc[i:i + bs])
            q['X'] = S.X[tt[i:i + bs, None] + kq, cc[i:i + bs, None]]
            q['Y'] = S.X[tt[i:i + bs, None] + kh, cc[i:i + bs, None]]
            parts.append({k: v.cpu() for k, v in q.items()})
        d = {k: torch.cat([q[k] for q in parts]) for k in parts[0]}
        N, C = len(o), S.C
        res[f'{split}_t'] = o.cpu().numpy()
        for k in ('X', 'Y', 'R', 'V', 'r', 'Rbar'):
            res[f'{split}_{k}'] = d[k].reshape(N, C, -1).numpy()
        for k in ('s', 'typ', 'wmax'):
            res[f'{split}_{k}'] = d[k].reshape(N, C).numpy()
        Y, V, r = res[f'{split}_Y'], res[f'{split}_V'], res[f'{split}_r']
        print(f'[{split}] N {N} C {C} | mse V {((V - Y) ** 2).mean():.4f} r {((r - Y) ** 2).mean():.4f} | types '
              f'{np.bincount(res[f"{split}_typ"].ravel(), minlength=3).tolist()} ({time.time() - t0:.0f}s)', flush=True)
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    np.savez(out, **res)
    print('[done]', out, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    if len(sys.argv) > 4:
        H = int(sys.argv[4])                                                    # module global, read by top1 / origins / cache
    cache(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1)
