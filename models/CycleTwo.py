import torch
import torch.nn as nn
import math

class RecurrentCycle(torch.nn.Module):
    def __init__(self, cycle_len, channel_size):
        super(RecurrentCycle, self).__init__()
        self.cycle_len = cycle_len
        self.channel_size = channel_size
        self.data = torch.nn.Parameter(torch.zeros(cycle_len, channel_size), requires_grad=True)

    def forward(self, index, length):
        gather_index = (index.view(-1, 1) + torch.arange(length, device=index.device).view(1, -1)) % self.cycle_len  
        return self.data[gather_index]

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
            nn.ReLU())

    def forward(self, x):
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
            nn.Linear(d_ff, pred_len))

    def forward(self, x):
        x = self.linear(x)
        return x


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.ms = configs.features == 'MS'
        self.EPS = 1e-5
        patch_len = configs.patch_len
        patch_num = math.ceil(configs.seq_len / patch_len)
        variate_num = 1 if self.ms else configs.dec_in
        # embedding
        self.alpha = nn.Parameter(torch.ones([1]) * configs.alpha)
        self.beta = nn.Parameter(torch.ones([1]) * configs.beta)
        #self.correlation_embedding = nn.Conv1d(configs.dec_in, variate_num, 3, padding='same')
        self.value_embedding = Patch_Embedding(configs.seq_len, patch_num, patch_len, configs.d_model, configs.d_ff, variate_num)
        self.pos_embedding = nn.Parameter(torch.randn(1, variate_num, patch_num, configs.d_model))
        # head
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.head = De_Patch_Embedding(
                configs.pred_len, patch_num, configs.d_model, configs.d_ff, variate_num)

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.cycle_len = configs.cycle
        self.model_type = configs.model_type
        self.d_model = configs.d_model
        self.use_revin = configs.use_revin

        self.cycleQueue = RecurrentCycle(cycle_len=self.cycle_len, channel_size=self.enc_in)


        #TQNet部分
        self.use_tq = True  # ablation parameter, default: True
        self.channel_aggre = True   # ablation parameter, default: True

        if self.use_tq:
            self.temporalQuery = torch.nn.Parameter(torch.zeros(self.cycle_len, self.enc_in), requires_grad=True)
        
        if self.channel_aggre:
            self.channelAggregator = nn.MultiheadAttention(embed_dim=self.seq_len, num_heads=4, batch_first=True, dropout=0.5)
        # assert self.model_type in ['linear', 'mlp']
        # if self.model_type == 'linear':
        #     self.model = nn.Linear(self.seq_len, self.pred_len)
        # elif self.model_type == 'mlp':
        #     self.model = nn.Sequential(
        #         nn.Linear(self.seq_len, self.d_model),
        #         nn.ReLU(),
        #         nn.Linear(self.d_model, self.pred_len)
        #     )

    def forward(self, x_enc, cycle_index):
        #先是Cycle处理
        # x: (batch_size, seq_len, enc_in), cycle_index: (batch_size,)

        # instance norm
        if self.use_revin:
            seq_mean = torch.mean(x_enc, dim=1, keepdim=True)
            seq_var = torch.var(x_enc, dim=1, keepdim=True) + 1e-5
            x_enc = (x_enc - seq_mean) / torch.sqrt(seq_var)

        # b,s,c -> b,c,s
        x_input = x_enc.permute(0, 2, 1)

        if self.use_tq:
            gather_index = (cycle_index.view(-1, 1) + torch.arange(self.seq_len, device=cycle_index.device).view(1, -1)) % self.cycle_len
            query_input = self.temporalQuery[gather_index].permute(0, 2, 1)  # (b, c, s)
            if self.channel_aggre:
                channel_information = self.channelAggregator(query=query_input, key=x_input, value=x_input)[0]
            else:
                channel_information = query_input
        else:
            if self.channel_aggre:
                channel_information = self.channelAggregator(query=x_input, key=x_input, value=x_input)[0]
            else:
                channel_information = 0

        # remove the cycle of the input data
        x_enc = x_enc - self.cycleQueue(cycle_index, self.seq_len)

        x_enc = x_enc.permute(0, 2, 1)
        # normalization
        # x_obj = x_enc[:, [-1], :] if self.ms else x_enc
        # mean = torch.mean(x_obj, dim=-1, keepdim=True)
        # std = torch.std(x_obj, dim=-1, keepdim=True)
        # x_enc = (x_enc - torch.mean(x_enc, dim=-1, keepdim=True)) / (torch.std(x_enc, dim=-1, keepdim=True) + self.EPS)
        
        #添加通道融合后的信息
        #x_enc=x_input+channel_information

        # embedding
        x_obj = x_enc[:, [-1], :] if self.ms else x_enc
        #x_obj = self.alpha * x_obj + (1 - self.alpha) * self.correlation_embedding(x_enc)
        x_obj = self.alpha * x_obj + (1 - self.alpha) * channel_information
        x_obj = self.beta * self.value_embedding(x_obj) + (1 - self.beta) * self.pos_embedding
        # head
        y_out = self.head(x_obj).permute(0, 2, 1)

        # add back the cycle of the output data
        y_out = y_out + self.cycleQueue((cycle_index + self.seq_len) % self.cycle_len, self.pred_len)

        # de-normalization
        if self.use_revin:
            y_out = y_out * torch.sqrt(seq_var) + seq_mean
        return y_out


