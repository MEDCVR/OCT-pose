"""
Selective Multi-View PoseNet
– dynamic grid   – dropout from model_cfg   – same kwargs interface
"""

import torch, torch.nn as nn, torch.nn.functional as F

# ───────────────────────────── helpers ───────────────────────────── #
def GN(ch, groups: int = 16):
    return nn.GroupNorm(min(groups, ch), ch)

class SpatialSoftArgmax(nn.Module):
    """
    Performs soft-argmax over the spatial map of each channel.
    Returns coordinates in [-1,1] for x and y, concatenated per channel.
    Works with ANY spatial size (h,w).
    """
    def __init__(self):
        super().__init__()
        self.register_buffer("xs", torch.empty(0))
        self.register_buffer("ys", torch.empty(0))
        self.h = self.w = 0               # cached size

    def _build_grid(self, h: int, w: int, device):
        xs, ys = torch.meshgrid(
            torch.linspace(-1, 1, w, device=device),
            torch.linspace(-1, 1, h, device=device),
            indexing="xy")
        self.xs = xs.reshape(1, 1, h, w)
        self.ys = ys.reshape(1, 1, h, w)
        self.h, self.w = h, w

    def forward(self, feat):              # feat [B,C,h,w]
        _, _, h, w = feat.shape
        if h != self.h or w != self.w:
            self._build_grid(h, w, feat.device)

        prob = F.softmax(feat.flatten(2), dim=-1).view_as(feat)
        x = (prob * self.xs).sum(dim=(2, 3))
        y = (prob * self.ys).sum(dim=(2, 3))
        return torch.cat([x, y], dim=1)   # [B, 2C]

# ───────────────────────── backbone ──────────────────────────────── #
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
            self.short = nn.Sequential(nn.Conv2d(inp, out, 1, stride, bias=False), GN(out))
    def forward(self,x):
        y = F.relu(self.gn1(self.conv1(x)))
        y = self.gn2(self.conv2(y))
        return F.relu(y + self.short(x))

class ViewBackbone(nn.Module):
    """Small ResNet-18 style feature extractor that keeps spatial map."""
    def __init__(self, blocks, planes=64):
        super().__init__()
        self.inp = planes
        self.conv1 = nn.Conv2d(1, planes, 3, 1, 1, bias=False)
        self.gn1   = GN(planes)
        self.layer1 = self._make_layer(planes,   blocks[0], 1)
        self.layer2 = self._make_layer(planes*2, blocks[1], 2)
        self.layer3 = self._make_layer(planes*4, blocks[2], 2)
        self.layer4 = self._make_layer(planes*8, blocks[3], 1, dil=2)

        self.softarg = SpatialSoftArgmax()              # no fixed size!

    def _make_layer(self, planes, n, stride, dil=1):
        seq = [BasicBlock(self.inp, planes, stride, dil)]
        self.inp = planes
        seq += [BasicBlock(self.inp, planes, 1, dil) for _ in range(1, n)]
        return nn.Sequential(*seq)

    def forward(self,x):                                # [B,1,H,W]
        x=F.relu(self.gn1(self.conv1(x)))
        x=self.layer1(x); x=self.layer2(x); x=self.layer3(x); x=self.layer4(x)
        return self.softarg(x)                          # [B, 2C]

# ───────────────────── single-view heads ─────────────────────────── #
class PoseHead(nn.Module):
    def __init__(self, fin, fout, p_drop):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(fin, fin//2), nn.LayerNorm(fin//2), nn.ReLU(),
            nn.Dropout(p_drop), nn.Linear(fin//2, fout))
    def forward(self,f): return self.net(f)

class ConfHead(nn.Module):
    def __init__(self, fin):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.))
        self.net = nn.Sequential(
            nn.Linear(fin, fin//2), nn.LayerNorm(fin//2), nn.ReLU(),
            nn.Linear(fin//2,1))
    def forward(self,f): return self.scale*self.net(f)

# ───────────────────── multi-view network ────────────────────────── #
class SelectiveMultiViewPoseNet(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        # interface identical to your previous model
        self.num_views = kw["num_views"]; self.out_vals = kw["out_channels"]
        self.use_soft  = kw.get("use_soft_selection", True)
        self.k_select  = kw.get("k_select", 9)
        cfg            = kw["model_config"]

        self.backbone  = ViewBackbone(
            kw.get("backbone_blocks",[3,4,6,3]),
            kw.get("backbone_initial_planes",64))
        feat_dim       = self.backbone.inp*2            # 2 coords/channel

        self.pose_head = PoseHead(feat_dim, self.out_vals,
                                  getattr(cfg,"dropout_rate",0.2))
        self.conf_head = ConfHead(feat_dim)
        self.feat_drop = nn.Dropout(getattr(cfg,"feature_dropout_rate",0.0))

        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight,0,0.01); nn.init.constant_(m.bias,0)

    def forward(self,x):                                # [B,N,H,W]
        B,N,H,W = x.shape
        feats = self.backbone(x.view(B*N,1,H,W))        # [B*N,F]
        conf  = self.conf_head(feats.detach()).view(B,N)
        pose  = self.pose_head(self.feat_drop(feats)).view(B,N,-1)

        if self.use_soft:
            w = F.softmax(conf,1).unsqueeze(-1)
            return (pose*w).sum(1)

        top,idx = torch.topk(conf,self.k_select,1)
        sel = torch.gather(pose,1,idx.unsqueeze(-1).expand(-1,-1,self.out_vals))
        w   = F.softmax(top,1).unsqueeze(-1)
        return (sel*w).sum(1)

# ─────────────────────────── sanity test ─────────────────────────── #
if __name__ == "__main__":
    class DummyCfg: dropout_rate=0.2; feature_dropout_rate=0.1
    net = SelectiveMultiViewPoseNet(
            num_views=25, out_channels=33, k_select=9,
            use_soft_selection=False, model_config=DummyCfg(),
            backbone_blocks=[2,2,2,2])
    dummy = torch.randn(2,25,128,128)
    print(net(dummy).shape)        # torch.Size([2, 33])
