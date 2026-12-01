"""Volumetric inverter (Figs. 8–10, Eqs. 15–21). Volumes are [B,C,D,H,W]."""

import torch
from torch import nn
from torch.nn import functional as F


def conv_bn_relu(cin, cout, stride=1):
    return nn.Sequential(nn.Conv3d(cin, cout, 3, stride, 1, bias=False),
                         nn.BatchNorm3d(cout), nn.ReLU())


class EncoderStage(nn.Module):
    def __init__(self, cin, cout, stride, dilated, dropout):
        super().__init__()
        self.project = conv_bn_relu(cin, cout, stride)
        self.convs = nn.Sequential(*(conv_bn_relu(cout, cout) for _ in range(3)))
        self.dropout = nn.Dropout3d(dropout)
        self.branches = nn.ModuleList()
        if dilated:
            self.branches.extend(nn.Sequential(nn.Conv3d(cout, cout, 3, padding=d, dilation=d),
                                               nn.ReLU()) for d in (1, 2, 4))
            self.fuse = nn.Conv3d(3*cout, cout, 1)

    def forward(self, x):
        x = self.project(x)
        x = self.dropout(x + self.convs(x))
        if self.branches:
            x = self.fuse(torch.cat([branch(x) for branch in self.branches], dim=1))
        return x


class ASPP3d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.point = nn.Conv3d(channels, channels, 1)
        self.atrous = nn.ModuleList(nn.Conv3d(channels, channels, 3, padding=d, dilation=d)
                                    for d in (2, 12, 18))
        self.global_projection = nn.Sequential(nn.AdaptiveAvgPool3d(1),
                                               nn.Conv3d(channels, channels, 1))
        self.fuse = nn.Conv3d(5*channels, channels, 1)

    def forward(self, x):
        context = F.interpolate(self.global_projection(x), size=x.shape[2:], mode="trilinear",
                                align_corners=False)
        return self.fuse(torch.cat([self.point(x), *(branch(x) for branch in self.atrous),
                                    context], dim=1))


class CBAM3d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(1, channels // 16)
        self.shared = nn.Sequential(nn.Conv3d(channels, hidden, 1), nn.ReLU(),
                                    nn.Conv3d(hidden, channels, 1))
        self.spatial = nn.Conv3d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        avg = x.mean((2, 3, 4), keepdim=True)
        peak = x.amax((2, 3, 4), keepdim=True)
        x = x * (self.shared(avg) + self.shared(peak)).sigmoid()
        descriptors = torch.cat((x.mean(1, keepdim=True), x.amax(1, keepdim=True)), dim=1)
        return x * self.spatial(descriptors).sigmoid()


class DecoderStage(nn.Module):
    def __init__(self, cin, up_channels, skip_channels, dropout):
        super().__init__()
        self.dropout = nn.Dropout3d(dropout)
        self.up = nn.ConvTranspose3d(cin, up_channels, 3, stride=2, padding=1)
        fused = up_channels + skip_channels
        self.attention = CBAM3d(fused)
        self.conv = conv_bn_relu(fused, up_channels)

    def forward(self, x, skip):
        # Use the measured grid size on odd axes, e.g. the 15 survey lines.
        up = self.up(self.dropout(x), output_size=skip.shape[2:]).relu()
        fused = torch.cat((skip, up), dim=1)
        return up + self.conv(self.attention(self.dropout(fused)))


class Inverter3D(nn.Module):
    def __init__(self, classes=3, width=16, dropout=0.2):
        super().__init__()
        if classes < 2 or width < 1:
            raise ValueError("The softmax inverter requires >=2 classes and a positive width")
        c = width
        self.encoder = nn.ModuleList([
            EncoderStage(1, c, 1, False, dropout),
            EncoderStage(c, 2*c, 2, False, dropout),
            EncoderStage(2*c, 4*c, 2, True, dropout),
            EncoderStage(4*c, 8*c, 2, True, dropout),
        ])
        self.dropout = nn.Dropout3d(dropout)
        self.aspp = ASPP3d(8*c)
        self.bridge_conv = conv_bn_relu(8*c, 8*c)
        self.decoder = nn.ModuleList([DecoderStage(8*c, 8*c, 4*c, dropout),
                                      DecoderStage(8*c, 4*c, 2*c, dropout),
                                      DecoderStage(4*c, 2*c, c, dropout)])
        self.heads = nn.ModuleList(nn.Conv3d(ch, classes, 1) for ch in (8*c, 8*c, 4*c, 2*c))

    def forward(self, volume):
        """Four pre-softmax logits, ordered coarse to fine, all on the input grid."""
        if volume.ndim != 5 or volume.size(1) != 1:
            raise ValueError("Expected a single-channel volume [B,1,D,H,W]")
        skips = []
        x = volume
        for stage in self.encoder:
            x = stage(x)
            skips.append(x)
        x = self.dropout(self.aspp(self.dropout(x)))
        x = x + self.bridge_conv(x)
        features = [x]
        for stage, skip in zip(self.decoder, reversed(skips[:-1])):
            x = stage(x, skip)
            features.append(x)
        return tuple(F.interpolate(head(x), size=volume.shape[2:], mode="trilinear",
                                   align_corners=False) for head, x in zip(self.heads, features))
