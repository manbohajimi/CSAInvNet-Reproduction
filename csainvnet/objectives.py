"""Training objectives for the three stages. See README for unspecified choices."""

import torch
from torch import nn
from torch.nn import functional as F


def ms_ssim_loss(x, y, data_range=1.0):
    """Gaussian-window MS-SSIM on B-scans. The minimization objective is 1 - MS-SSIM."""
    if x.ndim != 4 or x.shape != y.shape or data_range <= 0:
        raise ValueError("Expected matching [B,C,H,W] scans and a positive data range")
    x, y = x.float(), y.float()
    powers = x.new_tensor((0.0448, 0.2856, 0.3001, 0.2363, 0.1333))
    terms = []
    for k in range(len(powers)):
        side = min(11, *x.shape[-2:])
        size = side if side % 2 else side - 1
        coord = torch.arange(size, device=x.device, dtype=x.dtype) - size // 2
        g = (-(coord ** 2) / (2 * 1.5 ** 2)).softmax(0)
        window = (g[:, None] * g[None, :]).expand(x.size(1), 1, size, size).contiguous()

        def avg(image):
            return F.conv2d(image, window, groups=x.size(1))

        mx, my = avg(x), avg(y)
        vx, vy = (avg(x*x) - mx.square()).clamp_min(0), (avg(y*y) - my.square()).clamp_min(0)
        cov = avg(x*y) - mx*my
        c1, c2 = (0.01 * data_range)**2, (0.03 * data_range)**2
        cs = (2*cov + c2) / (vx + vy + c2)
        if k == len(powers)-1 or min(x.shape[-2:]) < 2:
            luminance = (2*mx*my + c1) / (mx.square() + my.square() + c1)
            terms.append((cs*luminance).mean((-1, -2)))
            break
        terms.append(cs.mean((-1, -2)))
        x, y = F.avg_pool2d(x, 2), F.avg_pool2d(y, 2)
    p = powers[:len(terms)]
    score = torch.stack(terms).clamp(1e-8, 1).pow((p / p.sum()).view(-1, 1, 1))
    return 1 - score.prod(0).mean()


class InterpolationLoss(nn.Module):
    """Eqs. 8–9; inverse running loss magnitudes supply adaptive coefficients."""

    def __init__(self, l2=1e-6, decay=0.99, data_range=1.0):
        super().__init__()
        if l2 < 0 or not 0 <= decay < 1:
            raise ValueError("Expected l2 >= 0 and 0 <= decay < 1")
        self.l2 = l2
        self.decay = decay
        self.data_range = data_range
        self.register_buffer("running", torch.ones(3))

    def forward(self, prediction, target, interpolator):
        if prediction.shape != target.shape:
            raise ValueError("Interpolation prediction and target must match")
        penalty = sum(p.float().square().sum() for p in interpolator.parameters())
        terms = torch.stack((F.l1_loss(prediction, target),
                             ms_ssim_loss(prediction, target, self.data_range),
                             F.mse_loss(prediction, target) + self.l2 * penalty))
        if self.training:
            with torch.no_grad():
                self.running.lerp_(terms.detach().to(self.running), 1 - self.decay)
        inverse = self.running.clamp_min(1e-6).reciprocal()
        return ((inverse / inverse.sum()) * terms).sum()


class VGG16Features(nn.Module):
    """ImageNet VGG-16 relu3_3 features for Eq. 13 (inputs in RGB [0,1] units)."""

    def __init__(self, weights_path=None):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        if weights_path is None:
            network = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        else:
            network = vgg16(weights=None)
            network.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        self.features = network.features[:16].eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.features((x - self.mean) / self.std)


def adversarial(logits, real):
    losses = [F.binary_cross_entropy_with_logits(z, torch.full_like(z, float(real))) for z in logits]
    return torch.stack(losses).mean()


def discriminator_loss(gan, outputs, cluttered, clean):
    pairs = ((gan.dn, clean, outputs["clean_hat"]), (gan.dc, cluttered, outputs["clutter_hat"]))
    return sum((adversarial(d(real), True) + adversarial(d(fake.detach()), False)) * 0.5
               for d, real, fake in pairs)


def generator_losses(gan, outputs, cluttered, clean, perceptual):
    """Individual terms so the caller can supply the unreported loss weights."""
    n_hat = outputs["clean_hat"]
    with torch.no_grad():
        reference = perceptual(cluttered)
    return dict(
        adversarial=adversarial(gan.dn(n_hat), True) + adversarial(gan.dc(outputs["clutter_hat"]), True),
        cycle=F.l1_loss(outputs["clutter_cycle"], cluttered) + F.l1_loss(outputs["clean_cycle"], clean),
        attention=outputs["mask_n"].square().mean() + (outputs["mask_c"] + n_hat - cluttered).square().mean(),
        perceptual=F.mse_loss(perceptual(n_hat), reference),
    )


def inversion_loss(logits, labels, weights=(1, 1, 1, 1)):
    """Deep supervision on class indices [B,D,H,W], coarse to fine."""
    if len(logits) != 4 or len(weights) != 4 or min(weights) < 0 or sum(weights) <= 0:
        raise ValueError("Specify four nonnegative deep supervision weights with positive sum")
    if labels.dtype != torch.long or labels.shape != (logits[0].shape[0], *logits[0].shape[2:]):
        raise ValueError("Inversion targets must be int64 material class IDs [B,D,H,W]")
    return sum(w * F.cross_entropy(head, labels) for w, head in zip(weights, logits)) / sum(weights)
