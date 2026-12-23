"""Small causal LM. Only the prompt positions differ between the matched arms."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import BOS

VOCAB = 55296
WIDTH = 96


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.mlp = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, 3 * WIDTH),
            nn.GELU(),
            nn.Linear(3 * WIDTH, WIDTH),
        )

    def forward(self, x):
        b, t, d = x.shape
        h = self.qkv(self.pre(x)).view(b, t, 3, 4, d // 4)
        q, k, v = h.permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(x)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(VOCAB, WIDTH // 2)
        self.pos = nn.Embedding(48, WIDTH)
        self.net = nn.Sequential(*[Block() for _ in range(3)])
        self.head = nn.Sequential(
            nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH // 2), nn.LayerNorm(WIDTH // 2)
        )
        nn.init.normal_(self.token.weight, std=0.05)
        nn.init.normal_(self.pos.weight, std=0.03)

    def forward(self, x, positions):
        t = x.size(1)
        h = self.token(x).flatten(2) + self.pos(torch.arange(t, device=x.device))
        h = self.net(h)
        selected = h[torch.arange(len(x), device=x.device)[:, None], positions]
        return F.linear(self.head(selected), self.token.weight)


def pack(rows, arm):
    width = max(len(row[arm]) for row in rows) + 2
    assert width <= 48
    prompts = torch.tensor([r[arm] + [(0, 0)] * (width - len(r[arm])) for r in rows])
    end = torch.tensor([len(r[arm]) - 1 for r in rows])
    y = torch.tensor([r[2] for r in rows])
    assert (prompts[torch.arange(len(rows)), end, 1] == BOS).all()
    return prompts, end, y


def teach(x, last, y):
    x = x.clone()
    row = torch.arange(len(x), device=x.device)
    x[row, last + 1, 0] = BOS
    x[row, last + 1, 1] = y[:, 0]
    x[row, last + 2] = y[:, :2]
    return x, last[:, None] + torch.arange(3, device=x.device)


@torch.no_grad()
def generate(m, x, last):
    # The scorer never supplies labels. Right padding is invisible at prediction.
    x = x.clone()
    row = torch.arange(len(x), device=x.device)
    answer = []
    for j in range(3):
        at = last + j
        piece = m(x, at[:, None])[:, 0].argmax(-1)
        answer.append(piece)
        if j < 2:
            x[row, at + 1, 0] = x[row, at, 1]
            x[row, at + 1, 1] = piece
    return torch.stack(answer, 1)
