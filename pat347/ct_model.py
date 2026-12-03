"""PAT-347 real-world candidate-level deviation transport: arms (task 021a089f). All in query-normalised units; L = H = 96, patch 32.
Per candidate j: x0 = Xn[-32:], a_{j,0} = R'_j[-32:], a_{j,k} = V_j[(k-1)32 : k32] (k = 1, 2, 3), delta_{j,0} = x0 - a_{j,0}.
Candidate-level arms (prediction patch k = sum_j pi_j [a_{j,k} + m_j dhat_{j,k}]; dhat_{j,k} may use a_{j,0..k-1} only):
  zero        dhat = 0 -> exactly r (no correction; implementation gate)
  identity    dhat_k = delta_0
  scalar      dhat_k = g_k delta_0 (3 learned scalars, init 1)
  fixed       dhat_{k+1} = A dhat_k, one learned 32 x 32 A (init I)
  dyn         dhat_{k+1} = (I + G(a_{j,k})) dhat_k, G: 32 -> 64 -> 64 -> 1024 MLP, last layer zero (starts at identity)
  lie         dhat_{k+1} = exp(G(a_{j,k})) dhat_k, same G net (only run if dyn beats cand_mlp; conditional)
  cand_mlp    dhat_k = delta_0 + f(delta_0, a_0, a_1 [k >= 2], a_2 [k >= 3], onehot k), f: 131 -> 200 -> 200 -> 32 (73,032 params
              ~ dyn 72,832), last layer zero (starts at identity); same patch-level causal range as dyn.
Aggregate arms:
  agg_mlp     same f on the m-weighted aggregate reference: w = sum pi m, abar_k = sum pi m a_k / w, dbar_0 = x0 - abar_0,
              prediction patch k = rn_k + w (dbar_0 + f(dbar_0, abar_0, abar_1.., onehot k)); starts at the same prediction as
              identity (sum pi m delta_{j,0} = w dbar_0). Isolates per-candidate correction vs correcting the average.
  avg_full    rn + f(Xn, Rbar_n, rn), all 96 steps, f: 288 -> 140 -> 140 -> 96 (73,736 params), zero last layer (starts at r).
  direct      no retrieval: f(Xn), f: 96 -> 190 -> 190 -> 96 (73,056 params).
MLPs: GELU hidden activations.
Recipe change 2026-12-03 (after the Weather smoke + ct_diag on train/val only, user-approved plan A): every NETWORK input (generator
input a_k, MLP inputs) is clipped to +-INCLIP = 10 (the prediction path a_k + dhat and r are not clipped); buffer `off` = the
no-correction state (forward returns r), used when validation selects it."""
import torch
from torch import nn

P, K, INCLIP = 32, 3, 10.0


def cl(x):
    return x.clamp(-INCLIP, INCLIP)


def mlp(i, w, o):
    m = nn.Sequential(nn.Linear(i, w), nn.GELU(), nn.Linear(w, w), nn.GELU(), nn.Linear(w, o))
    nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
    return m


def causal_inp(d0, a, k):
    """[..., 131]: delta_0, a_0, a_1 (if k >= 2), a_2 (if k >= 3), onehot(k); a [..., K+1, P] (a_0..a_3); k in 1..3."""
    z = torch.zeros_like(d0)
    oh = torch.zeros(*d0.shape[:-1], K, device=d0.device, dtype=d0.dtype); oh[..., k - 1] = 1
    return torch.cat([cl(d0), cl(a[..., 0, :]), cl(a[..., 1, :]) if k >= 2 else z, cl(a[..., 2, :]) if k >= 3 else z, oh], -1)


class CT(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.register_buffer('off', torch.tensor(False))
        if arm == 'scalar':
            self.g = nn.Parameter(torch.ones(K))
        elif arm == 'fixed':
            self.A = nn.Parameter(torch.eye(P))
        elif arm in ('dyn', 'lie'):
            self.net = mlp(P, 64, P * P)
        elif arm in ('cand_mlp', 'agg_mlp'):
            self.net = mlp(4 * P + K, 200, P)
        elif arm == 'avg_full':
            self.net = mlp(3 * 96, 140, 96)
        elif arm == 'direct':
            self.net = mlp(96, 190, 96)
        else:
            assert arm in ('zero', 'identity'), arm

    def forward(self, Xn, Rn, Vn, pi, m, need_dhat=False):
        """Xn [B, 96], Rn [B, NC, 96], Vn [B, NC, 96], pi [B, NC], m [B, NC] bool -> yhat_n [B, 96] (and dhat [B, NC, K, P])."""
        B, NC = pi.shape
        rn = (pi[..., None] * Vn).sum(1)
        if bool(self.off):
            return (rn, torch.zeros(B, NC, K, P, device=rn.device)) if need_dhat else rn
        if self.arm == 'direct':
            return self.net(cl(Xn))
        if self.arm == 'avg_full':
            Rb = (pi[..., None] * Rn).sum(1)
            return rn + self.net(cl(torch.cat([Xn, Rb, rn], -1)))
        a = torch.cat([Rn[..., -P:, None].transpose(-1, -2), Vn.reshape(B, NC, K, P)], -2)      # [B, NC, K+1, P]
        x0 = Xn[:, -P:]
        if self.arm == 'agg_mlp':
            wm = pi * m
            w = wm.sum(1)                                                        # [B]
            ab = (wm[..., None, None] * a).sum(1) / w.clamp_min(1e-12)[:, None, None]
            db0 = x0 - ab[:, 0]
            corr = torch.cat([db0 + self.net(causal_inp(db0, ab, k)) for k in (1, 2, 3)], -1)
            return rn + w[:, None] * corr
        d0 = x0[:, None] - a[:, :, 0]                                            # [B, NC, P]
        if self.arm == 'zero':
            return rn
        out, d = [], d0
        for k in (1, 2, 3):
            if self.arm == 'identity':
                d = d0
            elif self.arm == 'scalar':
                d = self.g[k - 1] * d0
            elif self.arm == 'fixed':
                d = d @ self.A.T
            elif self.arm == 'dyn':
                d = d + (self.net(cl(a[:, :, k - 1])).view(B, NC, P, P) @ d[..., None])[..., 0]
            elif self.arm == 'lie':
                d = (torch.linalg.matrix_exp(self.net(cl(a[:, :, k - 1])).view(B, NC, P, P)) @ d[..., None])[..., 0]
            elif self.arm == 'cand_mlp':
                d = d0 + self.net(causal_inp(d0, a, k))
            out.append(d)
        dh = torch.stack(out, 2)                                                 # [B, NC, K, P]
        corr = ((pi * m)[..., None, None] * dh).sum(1).reshape(B, K * P)
        y = rn + corr
        return (y, dh) if need_dhat else y
