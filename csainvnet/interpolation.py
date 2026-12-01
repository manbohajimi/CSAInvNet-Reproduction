"""Adjacent B-scan interpolation (Figs. 2–4, Eqs. 1–7)."""

import torch
from torch import nn
from torch.nn import functional as F


def conv_relu(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.ReLU())


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def resize_flow(flow, size):
    h, w = flow.shape[-2:]
    scale = flow.new_tensor([size[1] / w, size[0] / h]).view(1, 2, 1, 1)
    return resize(flow, size) * scale


def warp(x, displacement):
    """Backward sampling with a source-to-intermediate displacement in pixels."""
    h, w = x.shape[-2:]
    y, u = torch.meshgrid(torch.arange(h, device=x.device, dtype=x.dtype),
                          torch.arange(w, device=x.device, dtype=x.dtype), indexing="ij")
    grid = torch.stack((u, y), dim=-1) - displacement.permute(0, 2, 3, 1)
    grid = (grid + 0.5) * x.new_tensor([2 / w, 2 / h]) - 1
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


class LocalBSA(nn.Module):
    def __init__(self, channels, window):
        super().__init__()
        if window < 1 or window % 2 == 0:
            raise ValueError("BSA requires a positive odd window")
        self.window = window
        self.query = nn.Conv2d(channels, channels, 1, bias=False)
        self.key = nn.Conv2d(channels, channels, 1, bias=False)
        self.value = nn.Conv2d(channels, channels, 1, bias=False)
        offset = torch.arange(window) - window // 2
        dy, dx = torch.meshgrid(offset, offset, indexing="ij")
        self.register_buffer("offsets", torch.stack((dx, dy)).reshape(1, 2, -1, 1).float())

    def forward(self, source, neighbor):
        b, c, h, w = source.shape

        def neighborhoods(x):
            return F.unfold(x, self.window, padding=self.window // 2).reshape(
                x.size(0), x.size(1), self.window ** 2, h * w)

        query = self.query(source).reshape(b, c, 1, h * w)
        scores = (query * neighborhoods(self.key(neighbor))).sum(1, keepdim=True) * c ** -0.5
        valid = neighborhoods(source.new_ones(1, 1, h, w)).bool()
        weights = scores.masked_fill(~valid, -torch.inf).softmax(2)
        appearance = (weights * neighborhoods(self.value(neighbor))).sum(2)
        # E[H_neighbor] - H_source equals the weighted sum of relative offsets.
        motion = (weights * self.offsets.to(weights.dtype)).sum(2)
        return appearance.reshape(b, c, h, w), motion.reshape(b, 2, h, w)


class BSABlock(nn.Module):
    def __init__(self, channels, window):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attention = LocalBSA(channels, window)
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(nn.Linear(channels, 4 * channels), nn.GELU(),
                                 nn.Linear(4 * channels, channels))

    def forward(self, pair):
        # Batch halves hold the two directions; both use the same projections.
        tokens = pair.permute(0, 2, 3, 1)
        norm = self.norm1(tokens).permute(0, 3, 1, 2)
        left, right = norm.chunk(2)
        appearance, motion = self.attention(norm, torch.cat((right, left)))
        tokens = tokens + appearance.permute(0, 2, 3, 1)
        return (tokens + self.mlp(self.norm2(tokens))).permute(0, 3, 1, 2), motion


class RefineNet(nn.Module):
    """Residual U-Net with warped appearance skips (Fig. 4; design informed by ref. 18)."""

    def __init__(self, width):
        super().__init__()
        channels = [width * 2**i for i in range(5)]
        self.input = conv_relu(6 + 2*width, width)
        self.down = nn.ModuleList(
            nn.Sequential(conv_relu(cin, cout, 2), conv_relu(cout, cout))
            for cin, cout in zip(channels, channels[1:]))
        self.fuse = nn.ModuleList(conv_relu(3*c, c) for c in channels[1:])
        self.up = nn.ModuleList(conv_relu(cin + cout, cout)
                                for cin, cout in zip(channels[:0:-1], channels[-2::-1]))
        self.residual = nn.Conv2d(width, 3, 3, padding=1)

    def forward(self, warped_scans, pyramid, displacement):
        encoder = []
        for i, feature in enumerate(pyramid):
            flow = resize_flow(displacement, feature.shape[-2:])
            warped_pair = torch.cat(warp(feature, flow).chunk(2), dim=1)
            if i == 0:
                x = self.input(torch.cat((warped_scans, warped_pair), dim=1))
            else:
                x = self.fuse[i-1](torch.cat((self.down[i-1](x), warped_pair), dim=1))
            encoder.append(x)
        for up, skip in zip(self.up, reversed(encoder[:-1])):
            x = up(torch.cat((resize(x, skip.shape[-2:]), skip), dim=1))
        return self.residual(x)


class Interpolator(nn.Module):
    """Two RGB-encoded B-scans -> one intermediate RGB-encoded B-scan."""

    def __init__(self, width=16, depths=(2, 2), window=3):
        super().__init__()
        if len(depths) != 2 or min(depths) < 1:
            raise ValueError("Specify a positive block count at each transformer scale")
        self.stem = conv_relu(3, width)
        self.half_scale = conv_relu(width, width * 2, 2)
        self.quarter_scale = conv_relu(width * 2, width * 4, 2)
        # All three low-level resolutions contribute to the 1/8 patch embedding.
        self.patch = nn.ModuleList(nn.Conv2d(cin, width, 2*s-1, s, s-1)
                                   for cin, s in zip((width, 2*width, 4*width), (8, 4, 2)))
        coarse = (8*width, 16*width)
        self.embed = nn.Conv2d(3 * width, coarse[0], 1)
        self.down = conv_relu(*coarse, stride=2)
        self.stages = nn.ModuleList(nn.ModuleList(BSABlock(ch, window) for _ in range(n))
                                    for ch, n in zip(coarse, depths))
        # Linear embeddings of Eq. (6) followed by a learned, coarse-to-fine
        # displacement correction conditioned on both motion and appearance.
        self.motion_embeddings = nn.ModuleList(nn.Conv2d(2 * n, width, 1) for n in depths)
        self.estimators = nn.ModuleList(nn.Sequential(conv_relu(ch + width + 2, width),
                                                      conv_relu(width, width),
                                                      nn.Conv2d(width, 2, 3, padding=1))
                                        for ch in coarse)
        self.refine = RefineNet(width)

    def forward(self, left, right, t=0.5):
        if left.shape != right.shape or left.ndim != 4 or left.size(1) != 3:
            raise ValueError("Expected equally sized [B,3,H,W] B-scans")
        if not 0 < t < 1:
            raise ValueError("The intermediate position t must lie between 0 and 1")
        pair = torch.cat((left, right))
        fine = self.stem(pair)
        half = self.half_scale(fine)
        low = [fine, half, self.quarter_scale(half)]
        x = self.embed(torch.cat([p(f) for p, f in zip(self.patch, low)], dim=1))
        appearances, motions, embeddings = [], [], []
        for i, stage in enumerate(self.stages):
            if i:
                x = self.down(x)
            offsets = []
            for block in stage:
                x, offset = block(x)
                offsets.append(offset)
            appearances.append(x)
            motions.append(torch.stack(offsets).mean(0))
            embeddings.append(self.motion_embeddings[i](torch.cat(offsets, 1)))
        flow = None
        for i in (1, 0):
            prior = motions[i] if flow is None else resize_flow(flow, motions[i].shape[-2:]) + motions[i]
            flow = prior + self.estimators[i](torch.cat((appearances[i], embeddings[i], prior), 1))
        shape = left.shape[-2:]
        fwd, rev = resize_flow(flow, shape).chunk(2)
        displacement = torch.cat((t * fwd, (1 - t) * rev))
        a, b = warp(pair, displacement).chunk(2)
        blend = (1 - t) * a + t * b
        return blend + self.refine(torch.cat((a, b), dim=1), low + appearances, displacement)
