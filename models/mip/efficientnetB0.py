"""
Selective Multi-View PoseNet
  – uses your exact kwargs interface
  – dropout comes from model_cfg
  – dilated backbone + soft-argmax (any H×W)
"""

import torch, torch.nn as nn, torch.nn.functional as F

# ───────────────────────────── helpers ──────────────────────────────
def GN(ch: int, groups: int = 16):
    """fixed-group GroupNorm (groups limited by channels)."""
    return nn.GroupNorm(min(groups, ch), ch)

class SpatialSoftArgmax(nn.Module):
    """
    Soft-argmax per-channel.  
    Returns (x,y) in -1…1 for each channel → shape = [B, 2C]
    """
    def __init__(self):
        super().__init__()
        self.register_buffer("_xs", torch.empty(0))
        self.register_buffer("_ys", torch.empty(0))
        self.h = self.w = 0

    def _build_grid(self, h: int, w: int, device):
        xs, ys = torch.meshgrid(torch.linspace(-1, 1, w, device=device),
                                torch.linspace(-1, 1, h, device=device),
                                indexing="xy")
        self._xs = xs[None, None]      # [1,1,h,w]
        self._ys = ys[None, None]
        self.h, self.w = h, w

    def forward(self, feat):           # [B,C,h,w]
        _, _, h, w = feat.shape
        if h != self.h or w != self.w:
            self._build_grid(h, w, feat.device)

        prob = F.softmax(feat.flatten(2), dim=-1).view_as(feat)
        x = (prob * self._xs).sum((2, 3))
        y = (prob * self._ys).sum((2, 3))
        return torch.cat([x, y], 1)    # [B, 2C]


# ─────────────────────────── backbone ───────────────────────────────
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inp, out, stride=1, dil=1):
        super().__init__()
        self.conv1 = nn.Conv2d(inp, out, 3, stride, dil, dilation=dil, bias=False)
        self.gn1   = GN(out)
        self.conv2 = nn.Conv2d(out, out, 3, 1, dil, dilation=dil, bias=False)
        self.gn2   = GN(out)
        self.short = nn.Sequential()
        if stride != 1 or inp != out:
            self.short = nn.Sequential(nn.Conv2d(inp, out, 1, stride, bias=False),
                                       GN(out))

    def forward(self, x):
        y = F.relu(self.gn1(self.conv1(x)))
        y = self.gn2(self.conv2(y))
        return F.relu(y + self.short(x))

class ViewBackbone(nn.Module):
    """
    ResNet-18-ish backbone that **keeps the spatial map** so we can apply
    soft-argmax (no fixed input size constraint).
    """
    def __init__(self, blocks, planes=64):
        super().__init__()
        self.inp = planes
        self.conv1 = nn.Conv2d(1, planes, 3, 1, 1, bias=False)
        self.gn1   = GN(planes)

        self.l1 = self._layer(planes,   blocks[0], stride=1)
        self.l2 = self._layer(planes*2, blocks[1], stride=2)
        self.l3 = self._layer(planes*4, blocks[2], stride=2)
        # dilated - keeps ~16× down-sample instead of 32×
        self.l4 = self._layer(planes*8, blocks[3], stride=1, dil=2)

        self.softarg = SpatialSoftArgmax()

    def _layer(self, planes, num_blocks, stride, dil=1):
        seq = [BasicBlock(self.inp, planes, stride=stride, dil=dil)]
        self.inp = planes
        seq += [BasicBlock(self.inp, planes, 1, dil=dil) for _ in range(1, num_blocks)]
        return nn.Sequential(*seq)

    def forward(self, x):                       # [B,1,H,W]
        x = F.relu(self.gn1(self.conv1(x)))
        x = self.l1(x); x = self.l2(x); x = self.l3(x); x = self.l4(x)
        return self.softarg(x)                  # [B, 2C]  (C = self.inp)


# ───────────────────────── single-view heads ────────────────────────
class PoseHead(nn.Module):
    def __init__(self, fin, fout, p_drop):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(fin, fin // 2), nn.LayerNorm(fin // 2), nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(fin // 2, fout))

    def forward(self, f): return self.net(f)

class ConfHead(nn.Module):
    def __init__(self, fin):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.net   = nn.Sequential(
            nn.Linear(fin, fin // 2), nn.LayerNorm(fin // 2), nn.ReLU(),
            nn.Linear(fin // 2, 1))

    def forward(self, f): return self.scale * self.net(f)


# ────────────────────── multi-view PoseNet ──────────────────────────
class SelectiveMultiViewPoseNet(nn.Module):
    """
    kwargs interface matches your previous model one-for-one.
    """
    def __init__(self, **kw):
        super().__init__()
        # ------- mandatory args (identical names) ----------
        self.num_views = kw['num_views']
        self.out_dim   = kw['out_channels']
        model_cfg      = kw['model_config']

        # ------- selection mode ----------------------------
        self.use_soft  = kw.get('use_soft_selection', True)
        self.k_select  = kw.get('k_select', 9)
        if not self.use_soft and not (0 < self.k_select <= self.num_views):
            raise ValueError("Invalid k_select")

        # ------- backbone ----------------------------------
        self.backbone = ViewBackbone(
            kw.get('backbone_blocks', [3, 4, 6, 3]),
            kw.get('backbone_initial_planes', 64))
        feat_dim = self.backbone.inp * 2            # after soft-argmax

        # ------- heads & dropout ---------------------------
        self.feat_drop = nn.Dropout(getattr(model_cfg, 'feature_dropout_rate', 0.0))
        self.pose_head = PoseHead(feat_dim, self.out_dim,
                                  getattr(model_cfg, 'dropout_rate', 0.2))
        self.conf_head = ConfHead(feat_dim)

        self._init_weights()

    # ------------------------------------------------------
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0.)

    # ------------------------------------------------------
    def forward(self, x):                           # [B,N,H,W]
        B, N, H, W = x.shape
        if N != self.num_views:
            raise ValueError(f"expected {self.num_views} views, got {N}")

        feats = self.backbone(x.view(B * N, 1, H, W))      # [B*N, F]
        conf  = self.conf_head(feats.detach()).view(B, N)  # stop-grad
        pose  = self.pose_head(self.feat_drop(feats)).view(B, N, self.out_dim)

        if self.use_soft:                                  # soft selection
            w = F.softmax(conf, 1).unsqueeze(-1)           # [B,N,1]
            return (pose * w).sum(1)                       # [B,C]

        # hard top-k
        top, idx = torch.topk(conf, self.k_select, dim=1)
        sel = torch.gather(pose, 1,
                           idx.unsqueeze(-1).expand(-1, -1, self.out_dim))
        w = F.softmax(top, 1).unsqueeze(-1)
        return (sel * w).sum(1)


# ─────────────────────────── sanity test ────────────────────────────
if __name__ == "__main__":
    class DummyCfg:
        dropout_rate = 0.2
        feature_dropout_rate = 0.1

    net = SelectiveMultiViewPoseNet(
        num_views=25, out_channels=33, k_select=9,
        use_soft_selection=False,
        model_config=DummyCfg(),
        backbone_blocks=[2, 2, 2, 2])     # tiny test net

    dummy = torch.randn(2, 25, 128, 128)
    print("output:", net(dummy).shape)    # → torch.Size([2, 33])
