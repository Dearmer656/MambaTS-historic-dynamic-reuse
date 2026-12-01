"""PAT-347: training-free FreshCast-style retriever (GPU, batched, causal).

For a forecast origin t (absolute index into the scaled series X [T, C]) the memory is X[t - MEM : t] only.
Two analogs per channel, both HMAX = 768 steps long (shorter horizons take a prefix):
  seasonal(P, M)  value at lead h = median over m = 0..M-1 of X[t + h - P * ceil((h + 1) / P) - m P]
                  (same phase, the most recent M periods whose value is already observed; indices before t - MEM are dropped,
                  at least one always remains because P * ceil(768 / P) <= MEM for every period used here)
  shape(k)        query = last QL = 96 steps; candidates = every window X[s - QL : s] of the memory whose full future
                  X[s : s + HMAX] is also in the memory (s <= t - HMAX); similarity = cosine of the mean-centred windows;
                  readout of candidate j = mu_q + sd_q * (future_j - mu_j) / sd_j (sd floored at SD_MIN); mean of the top k.
  R = w * seasonal(P, M) + (1 - w) * shape(k), clipped to +-CLIP.
(P, M, k, w) is chosen per channel on validation origins (see select.py)."""
import itertools

import torch

MEM, QL, HMAX, SD_MIN, CLIP = 2048, 96, 768, 0.01, 1000.0
MS, KS, WS = (1, 2, 4, 8), (1, 5, 20, 50, 200), (0.0, 0.25, 0.5, 0.75, 1.0)
PERIODS = {'ETTh1': (24, 168), 'ETTh2': (24, 168), 'ETTm1': (96, 672), 'ETTm2': (96, 672), 'weather': (144, 1008),
           'electricity': (24, 168), 'traffic': (24, 168)}
HS = (96, 192, 336, 720)


def true_median(v, valid):
    """v [..., M], valid [..., M] bool -> median over valid entries (mean of the two middle values when the count is even)."""
    big = torch.finfo(v.dtype).max
    s = torch.sort(torch.where(valid, v, torch.full_like(v, big)), -1).values
    n = valid.sum(-1, keepdim=True)
    lo, hi = s.gather(-1, (n - 1) // 2), s.gather(-1, n // 2)
    return ((lo + hi) / 2)[..., 0]


class Retriever:
    def __init__(self, X, periods, device):
        """X: scaled series [T, C] (numpy or tensor), all splits; only X[t - MEM : t] is ever read for origin t."""
        self.X = torch.as_tensor(X, dtype=torch.float32, device=device)
        self.periods = periods
        self.svars = list(itertools.product(periods, MS))                # 8 seasonal variants (P, M)
        self.params = None                                                # per-channel (si, ki, wi) LongTensors [C]

    def memory(self, t):
        """t: LongTensor [B] (all >= MEM) -> memory [B, C, MEM]."""
        assert int(t.min()) >= MEM
        idx = t[:, None] - MEM + torch.arange(MEM, device=t.device)       # [B, MEM]
        return self.X[idx].transpose(1, 2)

    def seasonal(self, mem):
        """mem [B, C, MEM] -> [B, 8, C, HMAX]."""
        out = []
        h = torch.arange(HMAX, device=mem.device)
        for P, M in self.svars:
            base = P * torch.div(h + P, P, rounding_mode='floor')         # P * ceil((h + 1) / P)
            pos = MEM + h[:, None] - base[:, None] - P * torch.arange(M, device=mem.device)[None]   # [HMAX, M] index into mem
            valid = pos >= 0
            v = mem[..., pos.clamp_min(0)]                                # [B, C, HMAX, M]
            out.append(true_median(v, valid.expand_as(v)))
        return torch.stack(out, 1)

    def shape(self, mem, chunk=64):
        """mem [B, C, MEM] -> [B, 5, C, HMAX] (top-k means for k in KS), computed in channel chunks."""
        B, C, _ = mem.shape
        res = []
        for c0 in range(0, C, chunk):
            m = mem[:, c0:c0 + chunk]                                     # [B, c, MEM]
            q = m[..., -QL:]
            mu_q, sd_q = q.mean(-1, keepdim=True), q.std(-1, unbiased=False, keepdim=True).clamp_min(SD_MIN)
            win = m[..., :MEM - HMAX].unfold(-1, QL, 1)                   # windows ending at s = QL .. MEM - HMAX: [B, c, S, QL]
            mu_w = win.mean(-1)
            sd_w = win.std(-1, unbiased=False).clamp_min(SD_MIN)
            qc = q - mu_q
            wc = win - mu_w[..., None]
            sim = (wc @ qc[..., None])[..., 0] / (wc.norm(dim=-1) * qc.norm(dim=-1, keepdim=True) + 1e-12)   # [B, c, S]
            top = sim.topk(max(KS), -1).indices                           # [B, c, 200], sorted by similarity
            fut = m[..., QL:].unfold(-1, HMAX, 1)                         # future of window j: m[j + QL : j + QL + HMAX]: [B, c, S, HMAX]
            bi = torch.arange(B, device=m.device)[:, None, None]
            ci = torch.arange(m.shape[1], device=m.device)[None, :, None]
            f = fut[bi, ci, top]                                          # [B, c, 200, HMAX]
            r = mu_q[..., None] + sd_q[..., None] * (f - mu_w[bi, ci, top][..., None]) / sd_w[bi, ci, top][..., None]
            cs = r.cumsum(2)
            res.append(torch.stack([cs[:, :, k - 1] / k for k in KS], 1))  # [B, 5, c, HMAX]
        return torch.cat(res, 2)

    def variants(self, t):
        mem = self.memory(t)
        return self.seasonal(mem), self.shape(mem)

    @staticmethod
    def mix(S, Sh, si, ki, w):
        """S [B, 8, C, H], Sh [B, 5, C, H]; si, ki [C] long; w [C] float -> [B, C, H] clipped."""
        C = S.shape[2]
        c = torch.arange(C, device=S.device)
        s = S[:, si, c]                                                   # [B, C, H]
        sh = Sh[:, ki, c]
        return (w[None, :, None] * s + (1 - w[None, :, None]) * sh).clamp(-CLIP, CLIP)

    @torch.no_grad()
    def __call__(self, t):
        """t LongTensor [B] -> R [B, HMAX, C] with the selected per-channel parameters."""
        si, ki, wi = self.params
        S, Sh = self.variants(t)
        w = torch.tensor(WS, device=S.device)[wi]
        return self.mix(S, Sh, si, ki, w).transpose(1, 2)

    def set_params(self, si, ki, wi):
        dev = self.X.device
        self.params = tuple(torch.as_tensor(a, dtype=torch.long, device=dev) for a in (si, ki, wi))
