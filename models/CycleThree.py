import torch
import torch.nn as nn
import math

# ===============================
# Recurrent Cycle (unchanged)
# ===============================
class RecurrentCycle(nn.Module):
    def __init__(self, cycle_len, channel_size):
        super(RecurrentCycle, self).__init__()
        self.cycle_len = cycle_len
        self.channel_size = channel_size
        self.data = nn.Parameter(torch.zeros(cycle_len, channel_size), requires_grad=True)

    def forward(self, index, length):
        gather_index = (index.view(-1, 1) +
                        torch.arange(length, device=index.device).view(1, -1)) % self.cycle_len
        return self.data[gather_index]   # (B, L, C)


# ===============================
# Patch Embedding (unchanged)
# ===============================
class Patch_Embedding(nn.Module):
    def __init__(self, seq_len, patch_num, patch_len, d_model, d_ff, variate_num):
        super(Patch_Embedding, self).__init__()
        self.pad_num = patch_num * patch_len - seq_len
        self.patch_len = patch_len
        self.linear = nn.Sequential(
            nn.LayerNorm([variate_num, patch_num, patch_len]),
            nn.Linear(patch_len, d_ff),
            nn.LayerNorm([variate_num, patch_num, d_ff]),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
            nn.LayerNorm([variate_num, patch_num, d_model]),
            nn.ReLU()
        )

    def forward(self, x):
        # x: (B, C, L)
        x = nn.functional.pad(x, (0, self.pad_num))
        x = x.unfold(2, self.patch_len, self.patch_len)
        x = self.linear(x)
        return x


class De_Patch_Embedding(nn.Module):
    def __init__(self, pred_len, patch_num, d_model, d_ff, variate_num):
        super(De_Patch_Embedding, self).__init__()
        self.linear = nn.Sequential(
            nn.Flatten(2),
            nn.Linear(patch_num * d_model, d_ff),
            nn.LayerNorm([variate_num, d_ff]),
            nn.ReLU(),
            nn.Linear(d_ff, pred_len)
        )

    def forward(self, x):
        return self.linear(x)


# ===============================
# Main Model
# ===============================
class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()

        # -------- basic config --------
        self.task_name = configs.task_name
        self.ms = configs.features == 'MS'
        self.EPS = 1e-5
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.use_revin = configs.use_revin

        patch_len = configs.patch_len
        patch_num = math.ceil(configs.seq_len / patch_len)
        variate_num = 1 if self.ms else configs.dec_in

        # -------- embedding --------
        self.alpha = nn.Parameter(torch.ones(1) * configs.alpha)
        self.beta = nn.Parameter(torch.ones(1) * configs.beta)

        self.value_embedding = Patch_Embedding(
            configs.seq_len, patch_num, patch_len,
            configs.d_model, configs.d_ff, variate_num
        )
        self.pos_embedding = nn.Parameter(
            torch.randn(1, variate_num, patch_num, configs.d_model)
        )

        if self.task_name in ['long_term_forecast', 'short_term_forecast']:
            self.head = De_Patch_Embedding(
                configs.pred_len, patch_num,
                configs.d_model, configs.d_ff, variate_num
            )

        # ============================================================
        # === [AMCRF] Innovation 1: Adaptive Multi-Cycle Modeling ===
        # ============================================================
        self.cycle_lens = configs.multi_cycles    # e.g. [24, 168]
        self.num_cycles = len(self.cycle_lens)

        self.cycleQueues = nn.ModuleList([
            RecurrentCycle(W, self.enc_in) for W in self.cycle_lens
        ])

        # cycle gate (data-adaptive)
        self.cycle_gate = nn.Sequential(
            nn.Linear(self.seq_len, self.num_cycles),
            nn.Softmax(dim=-1)
        )

        # ============================================================
        # === [CG-TQ] Innovation 3: Cycle-Guided Temporal Query ===
        # ============================================================
        self.use_tq = True
        self.channel_aggre = True

        self.temporalQuery = nn.Parameter(
            torch.zeros(max(self.cycle_lens), self.enc_in),
            requires_grad=True
        )

        self.query_fusion = nn.Linear(self.enc_in, self.enc_in)

        self.query_gate = nn.Sequential(
            nn.Linear(self.enc_in, self.enc_in),
            nn.Sigmoid()
        )

        if self.channel_aggre:
            self.channelAggregator = nn.MultiheadAttention(
                embed_dim=self.seq_len,
                num_heads=4,
                batch_first=True,
                dropout=0.5
            )

    # ===============================
    # Forward
    # ===============================
    def forward(self, x_enc, cycle_index):
        # x_enc: (B, L, C)
        B, L, C = x_enc.shape

        # -------- RevIN --------
        if self.use_revin:
            seq_mean = x_enc.mean(dim=1, keepdim=True)
            seq_var = x_enc.var(dim=1, keepdim=True) + self.EPS
            x_enc = (x_enc - seq_mean) / torch.sqrt(seq_var)

        # ============================================================
        # === [AMCRF] multi-cycle removal
        # ============================================================
        cycle_feats = []
        for cq, W in zip(self.cycleQueues, self.cycle_lens):
            cycle_feats.append(
                cq(cycle_index % W, self.seq_len)
            )  # (B, L, C)

        cycle_feats = torch.stack(cycle_feats, dim=-1)  # (B, L, C, K)

        # adaptive weights
        gate = self.cycle_gate(x_enc.mean(dim=-1))      # (B, K)
        gate = gate.view(B, 1, 1, self.num_cycles)

        cycle = (cycle_feats * gate).sum(dim=-1)        # (B, L, C)

        # remove cycle
        x_res = x_enc - cycle

        # ============================================================
        # === [CG-TQ] Cycle-guided Temporal Query
        # ============================================================
        x_input = x_res.permute(0, 2, 1)  # (B, C, L)

        gather_index = (
            cycle_index.view(-1, 1) +
            torch.arange(self.seq_len, device=x_enc.device).view(1, -1)
        ) % max(self.cycle_lens)

        base_query = self.temporalQuery[gather_index]   # (B, L, C)

        # fuse cycle info into query
        cycle_q = self.query_fusion(cycle.detach())     # (B, L, C)
        gate_q = self.query_gate(x_res)                 # (B, L, C)

        query = gate_q * base_query + (1 - gate_q) * cycle_q
        query = query.permute(0, 2, 1)                  # (B, C, L)

        if self.channel_aggre:
            channel_information = self.channelAggregator(
                query=query,
                key=x_input,
                value=x_input
            )[0]
        else:
            channel_information = query

        # ============================================================
        # Embedding & Head
        # ============================================================
        x_res = x_res.permute(0, 2, 1)
        x_obj = x_res[:, [-1], :] if self.ms else x_res

        x_obj = self.alpha * x_obj + (1 - self.alpha) * channel_information
        x_obj = self.beta * self.value_embedding(x_obj) + (1 - self.beta) * self.pos_embedding

        y_out = self.head(x_obj).permute(0, 2, 1)

        # add future cycle
        future_cycle = []
        for cq, W in zip(self.cycleQueues, self.cycle_lens):
            future_cycle.append(
                cq((cycle_index + self.seq_len) % W, self.pred_len)
            )

        future_cycle = torch.stack(future_cycle, dim=-1)
        future_cycle = (future_cycle * gate).sum(dim=-1)

        y_out = y_out + future_cycle

        # de-norm
        if self.use_revin:
            y_out = y_out * torch.sqrt(seq_var) + seq_mean

        return y_out
