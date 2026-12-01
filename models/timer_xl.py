import torch
from torch import nn
from layers.Transformer_EncDec import TimerBlock, TimerLayer
from layers.SelfAttention_Family import AttentionLayer, TimeAttention


class Model(nn.Module):
    """
    Timer-XL: Long-Context Transformers for Unified Time Series Forecasting 

    Paper: https://arxiv.org/abs/2410.04803
    
    GitHub: https://github.com/thuml/Timer-XL
    
    Citation: @article{liu2024timer,
        title={Timer-XL: Long-Context Transformers for Unified Time Series Forecasting},
        author={Liu, Yong and Qin, Guo and Huang, Xiangdong and Wang, Jianmin and Long, Mingsheng},
        journal={arXiv preprint arXiv:2410.04803},
        year={2024}
    }
    """
    def __init__(self, configs):
        super().__init__()
        self.input_token_len = configs.input_token_len
        self.embedding = nn.Linear(self.input_token_len, configs.d_model)
        self.output_attention = configs.output_attention
        self.blocks = TimerBlock(
            [
                TimerLayer(
                    AttentionLayer(
                        TimeAttention(True, attention_dropout=configs.dropout,
                                    output_attention=self.output_attention, 
                                    d_model=configs.d_model, num_heads=configs.n_heads,
                                    covariate=configs.covariate, flash_attention=configs.flash_attention,
                                    pos=getattr(configs, 'pos', 'rope')),
                                    configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        self.head = nn.Linear(configs.d_model, configs.output_token_len)
        self.use_norm = configs.use_norm
        self.blocks.grad_ckpt = getattr(configs, 'grad_ckpt', False)
        self.residual = getattr(configs, 'residual', False)
        if self.residual:                                                  # PAT-347: retrieval tokens R, own embedding
            self.r_embedding = nn.Linear(self.input_token_len, configs.d_model)

    def forecast_residual(self, x, R):
        """PAT-347. x [B, L, C] lookback, R [B, HR, C] retrieval forecast (HR = multiple of the token length).
        Per variable the token stream is the L/P lookback tokens followed by the HR/P retrieval tokens (causal mask as official).
        Output at the retrieval positions: y_hat = R + head(h) (in the lookback-normalised space), [B, HR, C]."""
        assert self.use_norm
        means = x.mean(1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x = x / stdev
        Rn = (R - means) / stdev
        B, _, C = x.shape
        P = self.input_token_len
        xt = x.permute(0, 2, 1).unfold(-1, P, P)                          # [B, C, Nx, P]
        rt = Rn.permute(0, 2, 1).unfold(-1, P, P)                         # [B, C, Nr, P]
        Nx, Nr = xt.shape[2], rt.shape[2]
        emb = torch.cat([self.embedding(xt), self.r_embedding(rt)], 2)    # [B, C, Nx + Nr, D]
        N = Nx + Nr
        h, _ = self.blocks(emb.reshape(B, C * N, -1), n_vars=C, n_tokens=N)
        out = self.head(h.reshape(B, C, N, -1)[:, :, Nx:])                # [B, C, Nr, P_out]
        out = out.reshape(B, C, -1).permute(0, 2, 1)                      # [B, HR, C]
        return (Rn + out) * stdev + means

    def forecast(self, x, x_mark, y_mark):
        if self.use_norm:
            means = x.mean(1, keepdim=True).detach()
            x = x - means
            stdev = torch.sqrt(
                torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x /= stdev
        B, _, C = x.shape
        # [B, C, L]
        x = x.permute(0, 2, 1)
        # [B, C, N, P]
        x = x.unfold(
            dimension=-1, size=self.input_token_len, step=self.input_token_len)
        N = x.shape[2]
        # [B, C, N, D]
        embed_out = self.embedding(x)
        # [B, C * N, D]
        embed_out = embed_out.reshape(B, C * N, -1)
        embed_out, attns = self.blocks(embed_out, n_vars=C, n_tokens=N)
        # [B, C * N, P]
        dec_out = self.head(embed_out)
        # [B, C, N * P]
        dec_out = dec_out.reshape(B, C, N, -1).reshape(B, C, -1)
        # [B, L, C]
        dec_out = dec_out.permute(0, 2, 1)

        if self.use_norm:
            dec_out = dec_out * stdev + means
        if self.output_attention:
            return dec_out, attns
        return dec_out

    def forward(self, x, x_mark, y_mark, R=None):
        if R is not None:
            return self.forecast_residual(x, R)
        return self.forecast(x, x_mark, y_mark)
