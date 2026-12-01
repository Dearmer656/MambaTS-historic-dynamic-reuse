"""PAT-347: FreshCast (arXiv 2610.07834, "Timely and Complementary Retrieval for Frozen Time Series Forecasters") as specified
in the paper (Sec. 3, Appendix A). Self-contained (torch / numpy / pandas) so that forecaster code in other repos can import it.

As specified in the paper
  splits        ETT 12/4/4 months, others 7:1:2; every channel standardized with its training-segment statistics
  query         the latest LQ = 96 steps, mean mu_q, std sd_q (window stds floored at 0.01)
  seasonal      same phase j = 1..J (J = 8) daily and weekly periods back within the most recent K = 112 days (at most 16);
                each uses the next min(H, P) observed steps, tiled when H > P; value readout y_i = y_i^+
  shape         pool = every admissible window of the recent K days + Q = 500 earlier windows with fixed random indices;
                the N = 200 with the highest shape cosine; readout mu_q + sd_q / sd_c (y^+ - mu_c); clipped to +-1000
  admissible    s + m <= t (window end s, continuation length m)
  descriptors   11: two family flags, shape similarity, age, two phase distances (daily, weekly), level gap |mu_c - mu_q| / sd_q,
                scale ratio log(sd_c / sd_q), three training-segment series statistics (daily / weekly autocorrelation, mean
                squared difference)
  RKR           pi_i = softmax_i(beta s_theta(z_i)), r = sum_i pi_i y_i; s_theta = linear + 11-64-64-1 MLP; beta one global
                inverse temperature (5,006 parameters in total, which matches a single learnable scalar)
  training      one model per H, shared across datasets: 209 channels (all ETTh1/ETTh2/ETTm1/ETTm2 and Weather channels, 80
                seeded Electricity and 80 seeded Traffic channels) x 150 random training-segment origins; loss
                min(||r - y||^2 / (H eps_c), c_max = 20), eps_c = per-channel validation MSE of the untrained rule;
                AdamW lr 2e-3, wd 1e-2, batch 256, 30 epochs, cosine decay, parameter EMA 0.995
  untrained     lam * median of same-phase values over the last M periods + (1 - lam) * mean of the top-k shape analogs,
                period, M, k, lam chosen per channel on the validation segment
  combination   y = f + w (r - f), w = clip(sum e d / sum d^2, 0, 1) over 100 validation origins x channels x steps,
                per forecaster, dataset and H; reused on every test origin
Not specified in the paper (taken from our PAT-315 reproduction)
  age = log(1 + lag / day); phase distance = circular distance of the lag modulo day (week) divided by half a day (week);
  mean squared difference as log(msd + 1e-6); descriptors standardized with their training mean / std; GELU; beta = exp(b0);
  untrained grid M in {1, 2, 4, 8}, k in {5, 20, 50, 200}, lam in {0, .25, .5, .75, 1}; validation origins: 100 drawn
  uniformly (seeded) from the validation segment, shared by all channels; training origins t in [LQ + week, n_train - H];
  "fixed random indices" of the distant pool = smallest rank of one fixed random permutation (seed 0); kernel seed 0.
"""
import copy
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

LQ, J, K_DAYS, N_SHAPE, Q_DIST = 96, 8, 112, 200, 500
SD_FLOOR, CLIP, C_MAX = 1e-2, 1000.0, 20.0
EPOCHS, BATCH, LR, WD, EMA = 30, 256, 2e-3, 1e-2, 0.995
N_ORIG, VAL_ORIGINS, N_SEED_CH = 150, 100, 80
NZ = 11
UR_M, UR_K, UR_LAM = (1, 2, 4, 8), (5, 20, 50, 200), (0.0, 0.25, 0.5, 0.75, 1.0)
CH = 128
DATASETS = {  # name: (csv, steps per day, ETT split?)
    'ETTh1': ('ETT-small/ETTh1.csv', 24, True), 'ETTh2': ('ETT-small/ETTh2.csv', 24, True),
    'ETTm1': ('ETT-small/ETTm1.csv', 96, True), 'ETTm2': ('ETT-small/ETTm2.csv', 96, True),
    'weather': ('weather/weather.csv', 144, False), 'electricity': ('electricity/electricity.csv', 24, False),
    'traffic': ('traffic/traffic.csv', 24, False)}


class Series:
    """Standardized series of one dataset + everything the memory needs (window stats, series statistics, distant order)."""

    def __init__(self, name, root, device):
        f, day, ett = DATASETS[name]
        df = pd.read_csv(f'{root}/{f}')
        Xn = df[df.columns[1:]].values.astype(np.float64)
        T = len(Xn)
        if ett:
            m = 30 * day
            self.b = (12 * m, 16 * m, 20 * m)                                   # ends of train / val / test
        else:
            n_tr, n_te = int(T * 0.7), int(T * 0.2)
            self.b = (n_tr, T - n_te, T)
        mu, sd = Xn[:self.b[0]].mean(0), Xn[:self.b[0]].std(0)                  # StandardScaler on the training segment
        self.X = torch.tensor((Xn - mu) / sd, dtype=torch.float32, device=device)
        self.name, self.day, self.week, self.K = name, day, 7 * day, K_DAYS * day
        self.C = self.X.shape[1]
        self.ws = win_stats(self.X)
        self.sdesc = series_desc(self.X[:self.b[0]], day)
        self.order = torch.randperm(T, generator=torch.Generator().manual_seed(0)).to(device)

    def val_origins(self, H, seed=0):
        o = torch.arange(self.b[0], self.b[1] - H + 1)
        return o[torch.randperm(len(o), generator=torch.Generator().manual_seed(seed))[:VAL_ORIGINS]].sort().values

    def test_origins(self, H):
        return torch.arange(self.b[1], self.b[2] - H + 1)


def win_stats(X):
    """mu[s], sd[s] of X[s-LQ:s] for s in [0, T]; NaN for s < LQ; raw population std."""
    Xd = X.double()
    z = torch.zeros(1, X.shape[1], dtype=torch.float64, device=X.device)
    c1, c2 = torch.cat([z, Xd.cumsum(0)]), torch.cat([z, Xd.square().cumsum(0)])
    mu = torch.full((len(X) + 1, X.shape[1]), float('nan'), dtype=torch.float64, device=X.device)
    sd = mu.clone()
    m = (c1[LQ:] - c1[:-LQ]) / LQ
    mu[LQ:] = m
    sd[LQ:] = ((c2[LQ:] - c2[:-LQ]) / LQ - m.square()).clamp_min(0).sqrt()
    return mu.float(), sd.float()


def series_desc(Xtr, day):
    """Per channel (daily acf, weekly acf, log mean squared difference) on the training segment."""
    def acf(l):
        a, b = Xtr[l:] - Xtr[l:].mean(0), Xtr[:-l] - Xtr[:-l].mean(0)
        return (a * b).mean(0) / (a.std(0, unbiased=False) * b.std(0, unbiased=False)).clamp_min(1e-8)
    msd = (Xtr[1:] - Xtr[:-1]).square().mean(0)
    return torch.stack([acf(day), acf(7 * day), torch.log(msd + 1e-6)], -1)


def cosine(S, s, c, qc, sq):
    """Cosine between the query shape and the windows ending at s (B N); 0 for flat windows."""
    mu, sd = S.ws
    kq = torch.arange(-LQ, 0, device=S.X.device)
    W = S.X[s[..., None] + kq, c[:, None, None]]
    sc = sd[s, c[:, None]]
    cos = (W @ qc[..., None])[..., 0] / (LQ * sc * sq[:, None]).clamp_min(1e-12)
    return torch.where((sc > 1e-6) & (sq[:, None] > 1e-6), cos, torch.zeros_like(cos))


def build(S, t, c, H):
    """Candidates of queries (t, c) [B]: s, period p (0 = shape analog), valid, descriptors z (B 216 11)."""
    mu, sd = S.ws
    dev, B = S.X.device, len(t)
    kq = torch.arange(-LQ, 0, device=dev)
    mq, sq = mu[t, c], sd[t, c]
    qc = S.X[t[:, None] + kq, c[:, None]] - mq[:, None]
    # seasonal analogs: s = t - j P, continuation length m = min(H, P) <= j P, so always admissible; need s >= LQ
    pers = torch.tensor([P for P in (S.day, S.week) for _ in range(J)], device=dev)
    ages = torch.tensor([P * j for P in (S.day, S.week) for j in range(1, J + 1)], device=dev)
    assert int(ages.max()) <= S.K
    s_se = t[:, None] - ages[None]
    v_se = s_se >= LQ
    s_se = torch.where(v_se, s_se, torch.full_like(s_se, LQ))
    cos_se = cosine(S, s_se, c, qc, sq)
    # shape analogs: recent pool t - K <= s, s + H <= t; distant pool s < t - K (Q fixed random indices)
    rec = t[:, None] - H - torch.arange(S.K - H + 1, device=dev)[None]
    ok = (S.order[None] >= LQ) & (S.order[None] < (t - S.K)[:, None])
    k = torch.sort(ok.float(), dim=1, descending=True, stable=True).indices[:, :Q_DIST]
    pool = torch.cat([rec, S.order[k]], 1)
    pval = torch.cat([rec >= LQ, ok.gather(1, k)], 1)
    cos = cosine(S, pool.clamp_min(LQ), c, qc, sq).masked_fill(~pval, -math.inf)
    top, ti = cos.topk(N_SHAPE, 1)
    v_sh = pval.gather(1, ti)
    s_sh = torch.where(v_sh, pool.gather(1, ti), (t - H)[:, None].clamp_min(LQ))
    top = torch.where(v_sh, top, torch.zeros_like(top))
    s = torch.cat([s_se, s_sh], 1)
    p = torch.cat([pers[None].expand(B, -1), torch.zeros_like(s_sh)], 1)
    valid = torch.cat([v_se, v_sh], 1)
    cs = torch.cat([cos_se, top], 1)
    d = (t[:, None] - s).float()
    dd, dw = d % S.day, d % S.week
    sqf = sq.clamp_min(SD_FLOOR)[:, None]
    gap = (mu[s, c[:, None]] - mq[:, None]).abs() / sqf
    ratio = torch.log(sd[s, c[:, None]].clamp_min(SD_FLOOR) / sqf)
    seas = (p > 0).float()
    z = torch.stack([seas, 1 - seas, cs, torch.log1p(d / S.day), torch.minimum(dd, S.day - dd) / (S.day / 2),
                     torch.minimum(dw, S.week - dw) / (S.week / 2), gap, ratio], -1)
    z = torch.cat([z, S.sdesc[c][:, None].expand(-1, s.shape[1], -1)], -1)
    return dict(s=s, p=p, valid=valid, z=z)


def readout(S, t, c, s, p, H):
    """Candidate predictions (B 216 H): value readout for seasonal analogs (next min(H, P) steps, tiled), shape readout otherwise."""
    mu, sd = S.ws
    kh = torch.arange(H, device=S.X.device)
    off = torch.where(p[..., None] > 0, kh % p.clamp_min(1)[..., None], kh)
    cont = S.X[s[..., None] + off, c[:, None, None]]
    mc, sc = mu[s, c[:, None]][..., None], sd[s, c[:, None]].clamp_min(SD_FLOOR)[..., None]
    mq, sq = mu[t, c][:, None, None], sd[t, c].clamp_min(SD_FLOOR)[:, None, None]
    return torch.where(p[..., None] > 0, cont, mq + sq / sc * (cont - mc)).clamp(-CLIP, CLIP)


class RKR(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(NZ, 1)
        self.mlp = nn.Sequential(nn.Linear(NZ, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))
        self.b0 = nn.Parameter(torch.zeros(()))                                  # global inverse temperature beta = exp(b0)
        self.register_buffer('zm', torch.zeros(NZ))
        self.register_buffer('zs', torch.ones(NZ))

    def forward(self, z, valid):
        zn = (z - self.zm) / self.zs
        sc = self.lin(zn)[..., 0] + self.mlp(zn)[..., 0]
        return torch.softmax((self.b0.exp() * sc).masked_fill(~valid, -math.inf), -1)


def untrained_parts(R, valid):
    """med (B 8 H): median of the value readouts of the last M periods (daily M.., weekly M..); sh (B 4 H): top-k shape means."""
    out = []
    for b in (0, J):
        for m in UR_M:
            v = R[:, b:b + m]
            vv = valid[:, b:b + m, None].expand_as(v)
            v = torch.where(vv, v, torch.full_like(v, float('nan')))
            out.append(torch.nanquantile(v, 0.5, dim=1))                         # even count: mean of the middle two
    sh = [R[:, 2 * J:2 * J + k].mean(1) for k in UR_K]
    return torch.stack(out, 1), torch.stack(sh, 1)


def chunks(C, dev):
    for i in range(0, C, CH):
        yield torch.arange(i, min(C, i + CH), device=dev)


@torch.no_grad()
def untrained_fit(S, origins, H):
    """Per-channel grid of the untrained rule on the validation origins: eps_c and the chosen indices."""
    C, dev = S.C, S.X.device
    nm = 2 * len(UR_M)
    a11 = torch.zeros(nm, C, dtype=torch.float64, device=dev)
    a22 = torch.zeros(len(UR_K), C, dtype=torch.float64, device=dev)
    a12 = torch.zeros(nm, len(UR_K), C, dtype=torch.float64, device=dev)
    kh = torch.arange(H, device=dev)
    for t0 in origins.tolist():
        for c in chunks(C, dev):
            t = torch.full_like(c, t0)
            sp = build(S, t, c, H)
            R = readout(S, t, c, sp['s'], sp['p'], H)
            y = S.X[t[:, None] + kh, c[:, None]]
            med, sh = untrained_parts(R, sp['valid'])
            e1, e2 = (med - y[:, None]).double(), (sh - y[:, None]).double()
            a11[:, c] += e1.square().sum(-1).T
            a22[:, c] += e2.square().sum(-1).T
            a12[..., c] += torch.einsum('bmh,bkh->mkb', e1, e2)
    lam = torch.tensor(UR_LAM, dtype=torch.float64, device=dev)[:, None, None, None]
    sse = lam ** 2 * a11[None, :, None] + 2 * lam * (1 - lam) * a12[None] + (1 - lam) ** 2 * a22[None, None]
    flat = sse.reshape(-1, C)
    best = flat.argmin(0)
    eps = (flat.min(0).values / (len(origins) * H)).float().clamp_min(1e-6)
    li, rest = best // (nm * len(UR_K)), best % (nm * len(UR_K))
    return eps, dict(lam=lam.flatten()[li].float(), med=rest // len(UR_K), sh=rest % len(UR_K))


def untrained_r(R, valid, ur, c):
    med, sh = untrained_parts(R, valid)
    i = torch.arange(len(c), device=R.device)
    lam = ur['lam'][c][:, None]
    return lam * med[i, ur['med'][c]] + (1 - lam) * sh[i, ur['sh'][c]]


def train_channels(series, seed=0):
    """(dataset, channel) pairs: all channels of ETT and Weather, 80 seeded channels of Electricity and Traffic."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for name, S in series.items():
        cs = range(S.C) if name not in ('electricity', 'traffic') else torch.randperm(S.C, generator=g)[:N_SEED_CH].sort().values.tolist()
        out += [(name, int(c)) for c in cs]
    return out


def train_rkr(series, eps, H, seed=0, log=print):
    """series: {name: Series} of all 7 datasets; eps: {name: [C]}. One RKR for this H, shared across datasets."""
    dev = next(iter(series.values())).X.device
    g = torch.Generator().manual_seed(seed)
    pairs = train_channels(series, seed)
    assert len(pairs) == 209, len(pairs)
    q = []                                                                       # (dataset index, t, c)
    names = list(series)
    for name, c in pairs:
        S = series[name]
        t = torch.randint(LQ + S.week, S.b[0] - H + 1, (N_ORIG,), generator=g)
        q += [(names.index(name), int(tt), c) for tt in t]
    Q = torch.tensor(q, device=dev)
    specs = {}
    with torch.no_grad():
        for di, name in enumerate(names):
            idx = (Q[:, 0] == di).nonzero()[:, 0]
            parts = [build(series[name], Q[i:i + CH, 1], Q[i:i + CH, 2], H) for i in idx.split(CH)]
            specs[di] = (idx, {k: torch.cat([p_[k] for p_ in parts]) for k in parts[0]})
    N = len(Q)
    z = torch.zeros(N, 2 * J + N_SHAPE, NZ, device=dev)
    valid = torch.zeros(N, 2 * J + N_SHAPE, dtype=torch.bool, device=dev)
    s_all = torch.zeros(N, 2 * J + N_SHAPE, dtype=torch.long, device=dev)
    p_all = torch.zeros_like(s_all)
    for di, (idx, sp) in specs.items():
        z[idx], valid[idx], s_all[idx], p_all[idx] = sp['z'], sp['valid'], sp['s'], sp['p']
    eps_q = torch.stack([eps[names[d]][c] for d, _, c in q]).to(dev)
    torch.manual_seed(seed)
    model = RKR().to(dev)
    zv = z[valid]
    model.zm.copy_(zv.mean(0)); model.zs.copy_(zv.std(0).clamp_min(1e-3))
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    steps = EPOCHS * math.ceil(N / BATCH)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    kh = torch.arange(H, device=dev)
    hist = []
    for ep in range(EPOCHS):
        perm = torch.randperm(N, generator=g).to(dev)
        tot = 0.0
        for i in range(0, N, BATCH):
            b = perm[i:i + BATCH]
            R = torch.empty(len(b), 2 * J + N_SHAPE, H, device=dev)
            Y = torch.empty(len(b), H, device=dev)
            for di, name in enumerate(names):                                    # readouts per dataset
                m = Q[b, 0] == di
                if m.any():
                    bb = b[m]
                    S = series[name]
                    R[m] = readout(S, Q[bb, 1], Q[bb, 2], s_all[bb], p_all[bb], H)
                    Y[m] = S.X[Q[bb, 1][:, None] + kh, Q[bb, 2][:, None]]
            pi = model(z[b], valid[b])
            r = (pi[..., None] * R).sum(1)
            loss = ((r - Y).square().mean(1) / eps_q[b]).clamp_max(C_MAX).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(EMA).add_(pm, alpha=1 - EMA)
            tot += float(loss) * len(b)
        hist.append(tot / N)
        log(f'[rkr H{H}] epoch {ep} loss {hist[-1]:.4f} beta {float(model.b0.exp()):.3f}')
    ema.eval()
    return ema, hist


@torch.no_grad()
def memory_forecast(S, model, t, c, H, ur=None):
    """r (B H) of the trained RKR for queries (t, c); with ur also the untrained-rule forecast."""
    sp = build(S, t, c, H)
    R = readout(S, t, c, sp['s'], sp['p'], H)
    r = (model(sp['z'], sp['valid'])[..., None] * R).sum(1)
    return (r, untrained_r(R, sp['valid'], ur, c)) if ur is not None else r
