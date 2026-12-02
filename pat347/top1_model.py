"""PAT-347 step 1 model: FreshCast top-1 + per-channel causal Timer-XL encoder over [d1 d2 d3 v1 v2 v3] (patch 32).
Timer-XL use_norm with the statistics of the current window X (mean, sqrt(var + 1e-5)): D / sd, (V - mu) / sd; output * sd + mu.
D and V have their own Linear(32, d) embeddings; Timer-XL TimerBlock (TimerLayer / AttentionLayer / TimeAttention, pos = path | rope | lie),
n_vars = 1 (causal mask); shared Linear(d, 32) head on the three v positions -> 96 steps.
arm 'full' = [d, v] (6 tokens), 'vonly' = [v] (3 tokens).
resid=True (direction 1): y_hat = V + sd * head(z), head zero-initialised, so training starts exactly at V (= FreshCast r).
cross=True: Timer-XL multivariate attention (n_vars = C, TimerMultivariateMask): every token attends the tokens of all channels at
its own or earlier positions; PaTH / Lie transport is taken from the key channel's own token stream (transport_scores)."""
import torch
from torch import nn

from layers.SelfAttention_Family import AttentionLayer, TimeAttention
from layers.Transformer_EncDec import TimerBlock, TimerLayer

P = 32


class Top1(nn.Module):
    def __init__(self, arm, pos, resid=False, cross=False, d_model=1024, d_ff=2048, n_heads=8, e_layers=1, dropout=0.1, activation='relu'):
        super().__init__()
        assert arm in ('full', 'vonly') and pos in ('path', 'rope', 'lie', 'nope')
        self.arm = arm
        self.emb_v = nn.Linear(P, d_model)
        if arm == 'full':
            self.emb_d = nn.Linear(P, d_model)
        self.blocks = TimerBlock([TimerLayer(AttentionLayer(TimeAttention(True, attention_dropout=dropout, d_model=d_model, num_heads=n_heads,
                                                                         pos=pos), d_model, n_heads),
                                             d_model, d_ff, dropout=dropout, activation=activation) for _ in range(e_layers)],
                                 norm_layer=nn.LayerNorm(d_model))
        self.head = nn.Linear(d_model, P)
        self.resid, self.cross = resid, cross
        if resid:
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, D, V, X):
        """D, V, X: [B, C, 96] (global-standardized space) -> y_hat [B, C, 96] in the same space."""
        B, C, T = V.shape
        mu = X.mean(-1, keepdim=True).detach()
        sd = torch.sqrt(torch.var(X, dim=-1, keepdim=True, unbiased=False) + 1e-5)
        n = -(-T // P)                                                          # H not a multiple of P (336): V edge-padded, output cropped
        Vp = V if n * P == T else torch.cat([V, V[..., -1:].expand(B, C, n * P - T)], -1)
        tok = [self.emb_v(((Vp - mu) / sd).unfold(-1, P, P))]                    # B C n d
        if self.arm == 'full':
            tok = [self.emb_d((D / sd).unfold(-1, P, P))] + tok
        N = sum(t.shape[2] for t in tok)
        if self.cross:                                                          # variable-major (C N) token order, as Timer-XL
            h, _ = self.blocks(torch.cat(tok, 2).reshape(B, C * N, -1), n_vars=C, n_tokens=N)
        else:
            h, _ = self.blocks(torch.cat(tok, 2).reshape(B * C, N, -1), n_vars=1, n_tokens=N)
        out = self.head(h.reshape(B, C, N, -1)[:, :, -n:]).reshape(B, C, n * P)[..., :T]
        return V + out * sd if self.resid else out * sd + mu
