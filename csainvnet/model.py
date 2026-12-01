"""Sparse survey lines -> interpolated volume -> clean volume -> inversion."""

import torch
from torch import nn

from .declutter import DCCycleGAN
from .interpolation import Interpolator
from .inverter import Inverter3D


class CSAInvNet(nn.Module):
    def __init__(self, classes=3, inverter_width=16, dropout=0.2,
                 interpolation_width=16, depths=(2, 2), window=3,
                 generator_width=64, mask_width=32):
        super().__init__()
        self.interpolator = Interpolator(interpolation_width, depths, window)
        self.declutter = DCCycleGAN(generator_width, mask_width)
        self.inverter = Inverter3D(classes, inverter_width, dropout)

    def forward(self, sparse, *, frame_batch=4, return_stages=False):
        """Interleave acquired lines and predicted midpoints; D_out = 2*D_in - 1."""
        if sparse.ndim != 5 or sparse.size(1) != 1 or sparse.size(2) < 2:
            raise ValueError("Expected [B,1,lines,H,W] with at least two acquired lines")
        if frame_batch < 1:
            raise ValueError("frame_batch must be positive")
        b, _, d, h, w = sparse.shape
        scans = sparse.transpose(1, 2)
        left = scans[:, :-1].reshape(-1, 1, h, w)
        right = scans[:, 1:].reshape(-1, 1, h, w)
        mids = []
        for a, z in zip(left.split(frame_batch), right.split(frame_batch)):
            mid = self.interpolator(a.expand(-1, 3, -1, -1), z.expand(-1, 3, -1, -1))
            mids.append(mid.mean(1, keepdim=True))
        mids = torch.cat(mids).reshape(b, d-1, 1, h, w)
        alternating = torch.stack((scans[:, :-1], mids), dim=2).flatten(1, 2)
        dense = torch.cat((alternating, scans[:, -1:]), dim=1)
        clean = []
        for frames in dense.flatten(0, 1).split(frame_batch):
            rgb = self.declutter.denoise(frames.expand(-1, 3, -1, -1))
            clean.append(rgb.mean(1, keepdim=True))
        clean = torch.cat(clean).reshape(b, 2*d-1, 1, h, w).transpose(1, 2).contiguous()
        logits = self.inverter(clean)
        probabilities = logits[-1].softmax(1)
        if return_stages:
            return dict(dense=dense.transpose(1, 2), clean=clean, logits=logits,
                        probabilities=probabilities)
        return probabilities

    def finetune_groups(self):
        """Sec. IV-A2 generator/inverter groups. The discriminators have a separate step."""
        encoder = self.inverter.encoder
        return [
            dict(params=self.interpolator.parameters(), lr=1e-4),
            dict(params=[p for module in (self.declutter.ucad, self.declutter.gn, self.declutter.gc)
                         for p in module.parameters()], lr=1e-4),
            dict(params=encoder.parameters(), lr=1e-5),
            dict(params=[p for name, p in self.inverter.named_parameters()
                         if not name.startswith("encoder.")], lr=1e-4),
        ]
