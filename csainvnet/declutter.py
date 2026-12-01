"""DCCycleGAN for unpaired cluttered and clean B-scans (Figs. 5–7)."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class MaskResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.convs = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
                                   nn.Conv2d(width, width, 3, padding=1), nn.ReLU())

    def forward(self, x):
        return x + self.convs(x)


class UCAD(nn.Module):
    """Six recurrent refinements of a single-channel, signed clutter mask."""

    def __init__(self, width=32):
        super().__init__()
        self.stripe = nn.Sequential(nn.Conv2d(4, width, 3, padding=1), nn.ReLU())
        # Four convolutions with identical inputs packed into one convolution.
        self.gates = nn.Conv2d(2 * width, 4 * width, 3, padding=1)
        self.residuals = nn.Sequential(*(MaskResidual(width) for _ in range(10)))
        self.readout = nn.Conv2d(width, 1, 3, padding=1)
        self.width = width

    def refine(self, scan, mask, hidden, cell):
        stripe = self.stripe(torch.cat((scan, mask), dim=1))
        i, f, g, o = self.gates(torch.cat((stripe, hidden), dim=1)).chunk(4, dim=1)
        cell = f.sigmoid() * cell + i.sigmoid() * g.tanh()
        hidden = o.sigmoid() * cell.tanh()
        return self.readout(self.residuals(hidden)), hidden, cell

    def forward(self, scan):
        b, _, h, w = scan.shape
        mask = scan.new_zeros(b, 1, h, w)
        hidden = scan.new_zeros(b, self.width, h, w)
        cell = torch.zeros_like(hidden)
        for _ in range(6):
            if self.training and torch.is_grad_enabled():
                mask, hidden, cell = checkpoint(self.refine, scan, mask, hidden, cell,
                                                use_reentrant=False)
            else:
                mask, hidden, cell = self.refine(scan, mask, hidden, cell)
        return mask


def conv(cin, cout, kernel=3, stride=1, dilation=1):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, stride, dilation * (kernel // 2),
                                   dilation=dilation), nn.ReLU())


def upsample(cin, cout):
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, 2, 1),
                         nn.ReflectionPad2d((0, 1, 0, 1)), nn.AvgPool2d(2, 1), nn.ReLU())


class Generator(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        c = width
        self.down1 = nn.Sequential(conv(4, c, 5), conv(c, 2*c, stride=2))
        self.down2 = nn.Sequential(conv(2*c, 2*c), conv(2*c, 4*c, stride=2))
        self.body = nn.Sequential(*(conv(4*c, 4*c, dilation=d) for d in (1, 1, 2, 4, 8, 16, 1, 1)))
        self.up1 = upsample(4*c, 2*c)
        self.up2 = upsample(2*c, c)
        self.skip2 = nn.Conv2d(4*c, 2*c, 1)
        self.skip1 = nn.Conv2d(2*c, c, 1)
        self.decode1 = conv(2*c, 2*c)
        self.output = nn.Sequential(conv(c, c//2), conv(c//2, 3))

    def forward(self, scan, mask):
        h, w = scan.shape[-2:]
        x = F.pad(torch.cat((scan, mask), dim=1), (0, -w % 4, 0, -h % 4), mode="replicate")
        e1 = self.down1(x)
        e2 = self.down2(e1)
        x = self.up1(self.body(e2))
        x = self.decode1(x + F.interpolate(self.skip2(e2), scale_factor=2, mode="nearest"))
        x = self.up2(x) + F.interpolate(self.skip1(e1), scale_factor=2, mode="nearest")
        return self.output(x)[..., :h, :w]


class MultiScaleDiscriminator(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        def make_branch():
            ops = []
            cin = 3
            for cout in (width, width*2, width*4, width*8):
                ops.extend([nn.ReflectionPad2d(1), nn.Conv2d(cin, cout, 4, stride=2),
                            nn.LeakyReLU(0.2)])
                cin = cout
            return nn.Sequential(*ops, nn.Conv2d(cin, 1, 1))
        self.branches = nn.ModuleList(make_branch() for _ in range(3))

    def forward(self, image):
        """Return patch logits. BCEWithLogits applies the sigmoid in the paper."""
        if min(image.shape[-2:]) < 64:
            raise ValueError("Discriminator training requires B-scan height and width >=64")
        logits = []
        for level, branch in enumerate(self.branches):
            if level:
                image = F.avg_pool2d(image, 3, 2, 1, count_include_pad=False)
            logits.append(branch(image))
        return tuple(logits)


class DCCycleGAN(nn.Module):
    def __init__(self, width=64, mask_width=32):
        super().__init__()
        self.ucad = UCAD(mask_width)
        self.gn = Generator(width)
        self.gc = Generator(width)
        self.dn = MultiScaleDiscriminator(width)
        self.dc = MultiScaleDiscriminator(width)

    def denoise(self, cluttered):
        return self.gn(cluttered, self.ucad(cluttered))

    def add_clutter(self, clean):
        return self.gc(clean, self.ucad(clean))

    def forward(self, cluttered, clean):
        mc, mn = self.ucad(cluttered), self.ucad(clean)
        n_hat, c_hat = self.gn(cluttered, mc), self.gc(clean, mn)
        return dict(mask_c=mc, mask_n=mn, clean_hat=n_hat, clutter_hat=c_hat,
                    clutter_cycle=self.add_clutter(n_hat), clean_cycle=self.denoise(c_hat))
