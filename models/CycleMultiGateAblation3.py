import torch 
import torch.nn as nn 
import math 
# =============================== 
# Recurrent Cycle 
# =============================== 
class RecurrentCycle(nn.Module): 
    def __init__(self, cycle_len, channel_size): 
        super(RecurrentCycle, self).__init__() 
        self.cycle_len = cycle_len 
        self.channel_size = channel_size 
        self.data = nn.Parameter(torch.zeros(cycle_len, channel_size), requires_grad=True) 
    def forward(self, index, length): 
        # index: (B,), length: L 
        gather_index = (index.view(-1, 1) + torch.arange(length, device=index.device).view(1, -1)) % self.cycle_len 
        return self.data[gather_index] # (B, L, C)

# =============================== 
# Learnable Channel-Weighted Pooling 
# =============================== 
class LearnableChannelPool(nn.Module): 
    """ 
    Learn a global channel-importance vector w (size C) and use it to aggregate (B, L, C) -> (B, L) by weighted sum over channels. 
    weights = softmax(w) ensures non-negative and sum-to-1. 
    """ 
    def __init__(self, channels: int, temperature: float = 1.0): 
        super().__init__() 
        self.channels = channels 
        self.temperature = temperature 
        # learnable logits (unconstrained) 
        self.logits = nn.Parameter(torch.zeros(channels)) 
    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        """ 
        x: (B, L, C) return: (B, L) 
        """ 
        assert x.dim() == 3 and x.size(-1) == self.channels, \
        f"Expected x shape (B,L,{self.channels}), got {tuple(x.shape)}" 
        # normalized weights over channels 
        w = torch.softmax(self.logits / self.temperature, dim=0) # (C,) 
        # weighted sum over channel dim 
        return (x * w.view(1, 1, -1)).sum(dim=-1) # (B, L)
    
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
# Main Model (AMCRF only)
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
        self.value_embedding = Patch_Embedding(configs.seq_len, patch_num, patch_len, configs.d_model, configs.d_ff, variate_num )
        self.pos_embedding = nn.Parameter(torch.randn(1, variate_num, patch_num, configs.d_model))
        if self.task_name in ['long_term_forecast', 'short_term_forecast']:
            self.head = De_Patch_Embedding( configs.pred_len, patch_num, configs.d_model, configs.d_ff, variate_num )

        # ============================================================
        # === [AMCRF] Adaptive Multi-Cycle Modeling (ONLY) === 
        # ============================================================

        # self.cycle_lens = configs.multi_cycles # e.g. [24, 168]
        # self.num_cycles = len(self.cycle_lens)
        # self.cycleQueues = nn.ModuleList([ RecurrentCycle(W, self.enc_in) for W in self.cycle_lens ])
        self.cycle_len = configs.cycle
        self.cycleQueue = RecurrentCycle(cycle_len=self.cycle_len, channel_size=self.enc_in)
        # >>> NEW: learnable channel-weighted pooling for gate input
        # input: (B,L,C) -> pooled: (B,L)
        self.channel_pool_for_gate = LearnableChannelPool(channels=self.enc_in, temperature=1.0)
        # data-adaptive gate: (B, L) -> (B, K)
        self.cycle_gate = nn.Sequential( nn.Linear(self.seq_len, self.num_cycles), nn.Softmax(dim=-1) )

        # ============================================================
        # === TQNet (keep original, NO cycle-guided modification) ===
        # ============================================================
        self.use_tq = False 
        self.channel_aggre = True
        self.tq_cycle_len = configs.cycle # keep old behavior
        if self.use_tq: 
            self.temporalQuery = nn.Parameter( torch.zeros(self.tq_cycle_len, self.enc_in), requires_grad=True )

        if self.channel_aggre: 
            self.channelAggregator = nn.MultiheadAttention( embed_dim=self.seq_len, num_heads=4, batch_first=True, dropout=0.5 )

    # =============================== 
    # Forward 
    # ===============================
    # ===============================
    # 消融实验1：不要多周期和TQ，只要CycleNet和Attention
    # ===============================
    def forward(self, x_enc, cycle_index):
        # x_enc: (B, L, C), cycle_index: (B,)
        B, L, C = x_enc.shape
        # -------- RevIN -------- 
        if self.use_revin: 
            seq_mean = x_enc.mean(dim=1, keepdim=True) # (B,1,C)
            seq_var = x_enc.var(dim=1, keepdim=True) + self.EPS # (B,1,C)
            x_enc = (x_enc - seq_mean) / torch.sqrt(seq_var) # (B,L,C)
        
        # ============================================================ 
        # === [AMCRF] multi-cycle removal 
        # ============================================================
        # cycle_feats = [] 
        # for cq, W in zip(self.cycleQueues, self.cycle_lens): 
        #     cycle_feats.append( cq(cycle_index % W, self.seq_len) ) # (B, L, C)

        # cycle_feats = torch.stack(cycle_feats, dim=-1) # (B, L, C, K)
        # # >>> CHANGED: use learnable channel-weighted pooling instead of mean over channels
        # gate_input = self.channel_pool_for_gate(x_enc) # (B, L)

        # gate = self.cycle_gate(gate_input) # (B, K) 

        # gate = gate.view(B, 1, 1, self.num_cycles) # (B, 1, 1, K)
        # cycle = (cycle_feats * gate).sum(dim=-1) # (B, L, C) 
        # remove cycle -> residual 
        # x_res = x_enc - cycle # (B, L, C)
        x_res = x_enc - self.cycleQueue(cycle_index, self.seq_len)

        # ============================================================ 
        # Channel aggregation (keep) 
        # ============================================================
        # (B,L,C) -> (B,C,L)
        x_input = x_res.permute(0, 2, 1) # (B, C, L)
        if self.use_tq: 
            gather_index = (cycle_index.view(-1, 1) + torch.arange(self.seq_len, device=cycle_index.device).view(1, -1)) % self.tq_cycle_len
            query_input = self.temporalQuery[gather_index].permute(0, 2, 1) # (B, C, L)
            if self.channel_aggre: 
                channel_information = self.channelAggregator( query=query_input, key=x_input, value=x_input )[0] # (B, C, L)
            else: 
                channel_information = query_input
        else:
            if self.channel_aggre: 
                channel_information = self.channelAggregator( query=x_input, key=x_input, value=x_input )[0] # (B, C, L) 
            else: 
                channel_information = 0

        # ============================================================ 
        # Embedding & Head
        # ============================================================
        x_obj = x_input[:, [-1], :] if self.ms else x_input # (B, variate_num, L)

        # fuse channel info 
        x_obj = self.alpha * x_obj + (1 - self.alpha) * channel_information

        # patch embed + pos
        x_obj = self.beta * self.value_embedding(x_obj) + (1 - self.beta) * self.pos_embedding

        # head
        y_out = self.head(x_obj).permute(0, 2, 1) # (B, pred_len, C or 1)

        # ============================================================ 
        # add back future cycle (multi-cycle) 
        # ============================================================
        # future_cycle = [] 
        # for cq, W in zip(self.cycleQueues, self.cycle_lens): 
        #     future_cycle.append( cq((cycle_index + self.seq_len) % W, self.pred_len) ) # (B, pred_len, C)

        # future_cycle = torch.stack(future_cycle, dim=-1) # (B, pred_len, C, K)

        # future_cycle = (future_cycle * gate).sum(dim=-1) # (B, pred_len, C)

        # y_out = y_out + future_cycle

        y_out = y_out + self.cycleQueue((cycle_index + self.seq_len) % self.cycle_len, self.pred_len)

        # -------- de-norm -------- 
        if self.use_revin: 
            y_out = y_out * torch.sqrt(seq_var) + seq_mean

        return y_out