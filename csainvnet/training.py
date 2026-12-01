"""Minibatch operations for simulation pretraining and measured-data fine-tuning."""

from contextlib import contextmanager

import torch
from .objectives import discriminator_loss, generator_losses, inversion_loss


def rgb(scan):
    if scan.ndim != 4 or scan.size(1) not in (1, 3):
        raise ValueError("Expected B-scans [B,1,H,W] or [B,3,H,W]")
    return scan.expand(-1, 3, -1, -1)


def gan_optimizers(gan):
    generators = [p for m in (gan.ucad, gan.gn, gan.gc) for p in m.parameters()]
    discriminators = [*gan.dn.parameters(), *gan.dc.parameters()]
    return torch.optim.Adam(generators, lr=1e-3), torch.optim.Adam(discriminators, lr=1e-3)


def gan_schedule(optimizer):
    """Step at the end of each epoch, reaching zero after epoch 200."""
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: max(0.0, 1 - epoch / 200))


@contextmanager
def fixed_discriminators(gan):
    params = [*gan.dn.parameters(), *gan.dc.parameters()]
    flags = [p.requires_grad for p in params]
    try:
        for p in params:
            p.requires_grad_(False)
        yield
    finally:
        for p, flag in zip(params, flags):
            p.requires_grad_(flag)


def gan_objective(gan, opt_d, cluttered, clean, perceptual, weights):
    """Update D on detached fakes; construct the differentiable G/UCAD objective."""
    cluttered, clean = rgb(cluttered), rgb(clean)
    outputs = gan(cluttered, clean)
    opt_d.zero_grad(set_to_none=True)
    loss_d = discriminator_loss(gan, outputs, cluttered, clean)
    loss_d.backward()
    opt_d.step()
    with fixed_discriminators(gan):
        losses = generator_losses(gan, outputs, cluttered, clean, perceptual)
    if weights is None:
        weights = dict(adversarial=1, cycle=10, attention=1, perceptual=1)
    loss_g = sum(weights[name] * value for name, value in losses.items())
    return loss_g, loss_d.detach()


def declutter_step(gan, opt_g, opt_d, cluttered, clean, perceptual, weights=None):
    opt_g.zero_grad(set_to_none=True)
    loss, loss_d = gan_objective(gan, opt_d, cluttered, clean, perceptual, weights)
    loss.backward()
    opt_g.step()
    return dict(generator=loss.detach(), discriminator=loss_d)


def interpolation_step(model, optimizer, objective, left, middle, right, augment=True):
    """Clean simulation triplets; use pretrained Gc/UCAD to synthesize clutter."""
    if left.shape != middle.shape or middle.shape != right.shape:
        raise ValueError("The three adjacent training lines must have equal shapes")
    with torch.no_grad():
        triplet = torch.stack((rgb(left), rgb(middle), rgb(right)))
        if augment:
            if torch.rand(()).item() < 0.5:
                triplet = triplet.flip((0,))  # Reverse survey-line order.
            if torch.rand(()).item() < 0.5:
                triplet = triplet.flip((-1,))
            triplet = triplet.rot90(int(torch.randint(4, ()).item()), (-2, -1))
        scans = model.declutter.add_clutter(triplet.flatten(0, 1))
        left, target, right = scans.chunk(3, dim=0)
    optimizer.zero_grad(set_to_none=True)
    loss = objective(model.interpolator(left, right), target, model.interpolator)
    loss.backward()
    optimizer.step()
    return loss.detach()


def inversion_step(inverter, optimizer, clean_volume, labels, weights=(1, 1, 1, 1)):
    optimizer.zero_grad(set_to_none=True)
    loss = inversion_loss(inverter(clean_volume), labels, weights)
    loss.backward()
    optimizer.step()
    return loss.detach()


def joint_step(model, opt_g, opt_d, dense_measured, labels, clean_frames, cluttered_frames,
               perceptual, interpolation_objective, frame_batch=4, gan_weights=None,
               stage_weights=(1., 1., 1.)):
    """Fine-tune all stages. Withhold the middle lines from the inference input."""
    if dense_measured.ndim != 5 or dense_measured.size(2) < 3 or dense_measured.size(2) % 2 == 0:
        raise ValueError("Use an odd number of consecutive dense lines for midpoint supervision")
    opt_g.zero_grad(set_to_none=True)
    gen, disc = gan_objective(model.declutter, opt_d, cluttered_frames, clean_frames,
                              perceptual, gan_weights)
    result = model(dense_measured[:, :, ::2], frame_batch=frame_batch, return_stages=True)

    def midpoints(volume):
        return volume[:, :, 1::2].transpose(1, 2).flatten(0, 1)

    interpolation = interpolation_objective(midpoints(result["dense"]), midpoints(dense_measured),
                                            model.interpolator)
    inversion = inversion_loss(result["logits"], labels)
    total = stage_weights[0]*gen + stage_weights[1]*interpolation + stage_weights[2]*inversion
    total.backward()
    opt_g.step()
    return dict(generator=gen.detach(), discriminator=disc, interpolation=interpolation.detach(),
                inversion=inversion.detach(), total=total.detach())
