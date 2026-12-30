"""SmallMLP, SmallCNN and SmallViT follow the course baselines.py for §2.5.
ResSmallCNN is a separate residual design for §4.3. All models start from
random initialization without pretrained weights.
"""
import torch
from torch import nn
from torch.nn import functional as F

class SmallCNN(nn.Module):
    """Three stages, 28 -> 14 -> 7; the last feature map is 7x7 (handout §4.3)."""

    def __init__(self, num_classes=7, widths=(48, 96, 192)):
        super().__init__()
        w1, w2, w3 = widths

        def blk(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        self.stem = blk(3, w1)
        self.stage1 = nn.Sequential(blk(w1, w1), nn.MaxPool2d(2))
        self.stage2 = nn.Sequential(blk(w1, w2), blk(w2, w2), nn.MaxPool2d(2))
        self.stage3 = nn.Sequential(blk(w2, w3), blk(w3, w3))
        self.head = nn.Linear(w3, num_classes)

    def forward(self, x):
        x = self.stage3(self.stage2(self.stage1(self.stem(x))))
        return self.head(F.adaptive_avg_pool2d(x, 1).flatten(1))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=2.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x, need_weights=False):
        h = self.norm1(x)
        a, w = self.attn(h, h, h, need_weights=need_weights, average_attn_weights=False)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x, w


class SmallViT(nn.Module):
    """patch 4 -> 7x7 = 49 tokens (+1 CLS); 4 layers, 4 heads, d=128 (handout §4.4)."""

    def __init__(self, num_classes=7, img_size=28, patch=4, dim=128, depth=4, heads=4):
        super().__init__()
        self.grid = img_size // patch
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid ** 2 + 1, dim))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, return_attention=False):
        t = self.patch_embed(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls_token.expand(x.size(0), -1, -1), t], dim=1) + self.pos_embed
        attns = []
        for blk in self.blocks:
            t, w = blk(t, need_weights=return_attention)
            if return_attention:
                attns.append(w)                     # (B, heads, 50, 50)
        logits = self.head(self.norm(t)[:, 0])
        return (logits, attns) if return_attention else logits



class SmallMLP(nn.Module):
    """No spatial prior: flatten 28x28x3 -> 256 -> 256 -> 7 (handout §4.2)."""

    def __init__(self, num_classes=7, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 28 * 28, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)




class ProjectionBlock(nn.Module):
    """Match the spatial stride and output channels on both paths."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
            nn.BatchNorm2d(cout),
        )

    def forward(self, x):
        return F.relu(self.branch(x) + self.shortcut(x))


class ResSmallCNN(nn.Module):
    """Keep SmallCNN's widths and GAP head, downsample inside the first two blocks."""

    def __init__(self, num_classes=7, widths=(48, 96, 192)):
        super().__init__()
        a, b, c = widths
        self.stage1 = ProjectionBlock(3, a, stride=2)
        self.stage2 = ProjectionBlock(a, b, stride=2)
        self.stage3 = ProjectionBlock(b, c, stride=1)
        self.head = nn.Linear(c, num_classes)

    def forward(self, x):
        features = self.stage3(self.stage2(self.stage1(x)))
        return self.head(F.adaptive_avg_pool2d(features, 1).flatten(1))


MODEL_TYPES = {"mlp": SmallMLP, "cnn": SmallCNN, "vit": SmallViT, "res_cnn": ResSmallCNN}


def build_model(name, config):
    return MODEL_TYPES[name](**config)


def default_config(name, hidden=256):
    return {
        'mlp': dict(num_classes=7,hidden=hidden),
        'cnn': dict(num_classes=7,widths=[48,96,192]),
        'res_cnn': dict(num_classes=7, widths=[48,96,192]),
        'vit': dict(num_classes=7,img_size=28,patch=4,dim=128,depth=4,heads=4),
    }[name]
