
import torch
from torch import nn
from einops import rearrange

class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config['model']['ConGuIFEs']['hidden_size'], 2 * config['model']['ConGuIFEs']['hidden_size']),
            nn.GELU(),
            nn.Dropout(config['model']['ConGuIFEs']['dropout']),
            nn.Linear(2 * config['model']['ConGuIFEs']['hidden_size'], config['model']['ConGuIFEs']['hidden_size']),
            nn.Dropout(config['model']['ConGuIFEs']['dropout']),
            nn.Sigmoid(),
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_normal_(self.net[0].weight)
        nn.init.xavier_normal_(self.net[3].weight)
        nn.init.normal_(self.net[0].bias, std=1e-6)
        nn.init.normal_(self.net[3].bias, std=1e-6)

    def forward(self, x):
        return self.net(x)


class MultiHeadedSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config['model']['ConGuIFEs']['num_heads']
        self.scale = config['model']['ConGuIFEs']['head_dim'] ** -0.5

        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(config['model']['ConGuIFEs']['dropout'])


        self.proj_q = nn.Linear(config['model']['ConGuIFEs']['hidden_size'],
                                config['model']['ConGuIFEs']['hidden_size'], bias=False)
        self.proj_k = nn.Linear(config['model']['ConGuIFEs']['hidden_size'],
                                config['model']['ConGuIFEs']['hidden_size'], bias=False)
        self.proj_v = nn.Linear(config['model']['ConGuIFEs']['hidden_size'],
                                config['model']['ConGuIFEs']['hidden_size'], bias=False)

    def forward(self, q, k, v, mask):
        qkv = (self.proj_q(q), self.proj_k(k), self.proj_v(v))
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)

        scores = self.scale * (torch.matmul(q, k.transpose(-1, -2)))

        if mask is not None:
            mask = mask[:, None, None, :].float()
            scores -= 10000.0 * (1.0 - mask)

        scores = self.dropout(self.attend(scores))
        h = torch.matmul(scores, v)
        h = rearrange(h, 'b h n d -> b n (h d)')
        return h


class ConGuIFE(nn.Module):
    def __init__(self, config):
        super(ConGuIFE, self).__init__()
        self.attention_left = MultiHeadedSelfAttention(config)
        self.norm = nn.LayerNorm(config['model']['ConGuIFEs']['hidden_size'], eps=1e-12)

        self.co_attention_left = MultiHeadedSelfAttention(config)
        self.FFN_left = FeedForward(config)








    def forward(self, x, y, x_mask, y_mask):
        x = self.norm(x + self.attention_left(x, x, x, x_mask))



        x = self.norm(x + self.co_attention_left(x, y, y, y_mask))


        x = self.norm(x + self.FFN_left(x))


        return x

class ConGuIFEs(nn.Module):
    def __init__(self, config):
        super(ConGuIFEs, self).__init__()
        self.conguiif = nn.ModuleList([ConGuIFE(config) for _ in range(config['model']['ConGuIFEs']['n_layers'])])
        self.num_layers = config['model']['ConGuIFEs']['n_layers']

    def forward(self, x, y, x_mask, y_mask):
        for i in range(self.num_layers):
            x = self.conguiif[i](x, y, x_mask, y_mask)

        return x
