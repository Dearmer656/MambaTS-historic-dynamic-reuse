"""PAT-347 real-world candidate-level deviation transport (task 021a089f, review 46befb07): candidate metadata and arrays.
Retrieval = the frozen PAT-347 FreshCast RKR (pat347/fc/fc_H{H}.pt), unchanged: r = sum_j pi_j V_j over the 216 candidates
(16 seasonal = 8 daily + 8 weekly, 200 shape analogs), pi = softmax over valid candidates (invalid -> pi = 0 exactly).
Compact metadata per (origin, channel) query: s (window end of every candidate), pi, m. The candidate type follows from its index
(0-7 daily, 8-15 weekly, 16-215 shape), so p is not stored. Arrays are rebuilt per batch from the standardised series.
  m_j = valid_j AND (p_j = 0 OR H <= p_j): the continuation is a real contiguous path s .. s+H-1 (shape analogs: s + H <= t by
        construction; seasonal with H <= P: s + H = t - jP + H <= t). Tiled seasonal readouts (H > P, e.g. Traffic daily P = 24)
        get m = 0: their V and pi stay in r, no correction, no renormalisation.
  R'_j = candidate prefix x[s-96:s] on the query scale with the SAME affine rule as its continuation readout V_j:
        shape: mu_q + sd_q / sd_c (x - mu_c), clipped to +-1000 (mu_c, sd_c = stats of the window ending at s, sd floored 0.01);
        seasonal: raw values (value readout).
  query RevIN: every array is mapped with (. - mu_q) / sd_q, sd_q = std of X[t-96:t] floored at 0.01 (= the FreshCast query stats).
build_safe = fc.build with invalid distant-pool indices replaced by a legal placeholder BEFORE the cosine gather (fc.build gathers
them and masks afterwards; outputs on valid candidates are identical, asserted in test_ct.py)."""
import hashlib
import math

import numpy as np
import torch

from pat347 import fc_official as fc

NC, PATCH = 2 * fc.J + fc.N_SHAPE, 32


def ptype(S, dev):
    return torch.tensor([S.day] * fc.J + [S.week] * fc.J + [0] * fc.N_SHAPE, device=dev)


def build_safe(S, t, c, H):
    mu, sd = S.ws
    dev, B = S.X.device, len(t)
    kq = torch.arange(-fc.LQ, 0, device=dev)
    mq, sq = mu[t, c], sd[t, c]
    qc = S.X[t[:, None] + kq, c[:, None]] - mq[:, None]
    pers = torch.tensor([P for P in (S.day, S.week) for _ in range(fc.J)], device=dev)
    ages = torch.tensor([P * j for P in (S.day, S.week) for j in range(1, fc.J + 1)], device=dev)
    s_se = t[:, None] - ages[None]
    v_se = s_se >= fc.LQ
    s_se = torch.where(v_se, s_se, torch.full_like(s_se, fc.LQ))
    cos_se = fc.cosine(S, s_se, c, qc, sq)
    rec = t[:, None] - H - torch.arange(S.K - H + 1, device=dev)[None]
    ok = (S.order[None] >= fc.LQ) & (S.order[None] < (t - S.K)[:, None])
    k = torch.sort(ok.float(), dim=1, descending=True, stable=True).indices[:, :fc.Q_DIST]
    pool = torch.cat([rec, S.order[k]], 1)
    pval = torch.cat([rec >= fc.LQ, ok.gather(1, k)], 1)
    safe = torch.where(pval, pool, torch.full_like(pool, fc.LQ))             # legal placeholder (window [0, 96) is always past)
    cos = fc.cosine(S, safe, c, qc, sq).masked_fill(~pval, -math.inf)
    top, ti = cos.topk(fc.N_SHAPE, 1)
    v_sh = pval.gather(1, ti)
    s_sh = torch.where(v_sh, pool.gather(1, ti), (t - H)[:, None].clamp_min(fc.LQ))
    top = torch.where(v_sh, top, torch.zeros_like(top))
    s = torch.cat([s_se, s_sh], 1)
    p = torch.cat([pers[None].expand(B, -1), torch.zeros_like(s_sh)], 1)
    valid = torch.cat([v_se, v_sh], 1)
    cs = torch.cat([cos_se, top], 1)
    d = (t[:, None] - s).float()
    dd, dw = d % S.day, d % S.week
    sqf = sq.clamp_min(fc.SD_FLOOR)[:, None]
    gap = (mu[s, c[:, None]] - mq[:, None]).abs() / sqf
    ratio = torch.log(sd[s, c[:, None]].clamp_min(fc.SD_FLOOR) / sqf)
    seas = (p > 0).float()
    z = torch.stack([seas, 1 - seas, cs, torch.log1p(d / S.day), torch.minimum(dd, S.day - dd) / (S.day / 2),
                     torch.minimum(dw, S.week - dw) / (S.week / 2), gap, ratio], -1)
    z = torch.cat([z, S.sdesc[c][:, None].expand(-1, s.shape[1], -1)], -1)
    return dict(s=s, p=p, valid=valid, z=z, cos=cs)


def load_rkr(H, dev):
    path = f'pat347/fc/fc_H{H}.pt'
    ck = torch.load(path, map_location=dev)
    model = fc.RKR().to(dev); model.load_state_dict(ck['model']); model.eval()
    return model, hashlib.sha256(open(path, 'rb').read()).hexdigest()[:12]


def origins(S, split, H, stride=1):
    """identical to pat347/top1_cache.origins (the PAT-347 caches)."""
    if split == 'train':
        return torch.arange(fc.LQ + S.week, S.b[0] - H + 1, stride)
    if split == 'val':
        return torch.arange(S.b[0], S.b[1] - H + 1)
    return S.test_origins(H)


@torch.no_grad()
def meta(S, model, t, c, H):
    sp = build_safe(S, t, c, H)
    pi = model(sp['z'], sp['valid'])
    m = sp['valid'] & ((sp['p'] == 0) | (H <= sp['p']))
    assert bool(((sp['s'] + H <= t[:, None]) | ~m).all()), 'a correctable candidate continuation reaches the query origin'
    assert bool((pi[~sp['valid']] == 0).all()), 'invalid candidate with nonzero weight'
    return sp['s'].int(), pi.float(), m, sp['cos']


@torch.no_grad()
def meta_split(S, model, o, H, bs=None):
    """metadata for every (origin, channel) of the origins o; flattened origin-major (index = i_origin * C + c); kept on the CPU.
    bs: queries per chunk, sized so the shape-cosine tensor [bs, pool ~ K + 500, 96] stays near 1 GB."""
    dev = S.X.device
    bs = bs or max(32, int(2.5e8 // ((S.K + fc.Q_DIST) * fc.LQ)))
    tt, cc = torch.meshgrid(o.to(dev), torch.arange(S.C, device=dev), indexing='ij')
    tt, cc = tt.reshape(-1), cc.reshape(-1)
    out = {k: [] for k in ('s', 'pi', 'm', 'cos1')}
    for i in range(0, len(tt), bs):
        s, pi, m, cos = meta(S, model, tt[i:i + bs], cc[i:i + bs], H)
        out['s'].append(s.cpu()); out['pi'].append(pi.cpu()); out['m'].append(m.cpu())
        out['cos1'].append(cos.gather(1, pi.argmax(1, keepdim=True))[:, 0].cpu())       # shape cosine of the top-weight candidate
    d = {k: torch.cat(v) for k, v in out.items()}
    d['t'], d['c'] = tt.cpu(), cc.cpu()
    return d


def arrays(S, t, c, s, H, pt):
    """query-normalised arrays for queries (t, c) [B] and candidate ends s [B, NC]:
    Xn [B, 96], Rn [B, NC, 96] (R'), Vn [B, NC, H], Y [B, H] (standardised data), mq, sq [B]."""
    dev = S.X.device
    mu, sd = S.ws
    p = pt[None].expand(len(t), -1)
    kq, kh = torch.arange(-fc.LQ, 0, device=dev), torch.arange(H, device=dev)
    mq, sq = mu[t, c], sd[t, c].clamp_min(fc.SD_FLOOR)
    X = S.X[t[:, None] + kq, c[:, None]]
    Y = S.X[t[:, None] + kh, c[:, None]]
    V = fc.readout(S, t, c, s, p, H)
    pre = S.X[s[..., None] + kq, c[:, None, None]]
    mc, sc = mu[s, c[:, None]][..., None], sd[s, c[:, None]].clamp_min(fc.SD_FLOOR)[..., None]
    R = torch.where(p[..., None] > 0, pre, (mq[:, None, None] + sq[:, None, None] / sc * (pre - mc)).clamp(-fc.CLIP, fc.CLIP))
    nq = lambda a, e: (a - mq.view(-1, *([1] * e))) / sq.view(-1, *([1] * e))
    return dict(Xn=nq(X, 1), Rn=nq(R, 2), Vn=nq(V, 2), Y=Y, mq=mq, sq=sq)
