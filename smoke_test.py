"""Check paper geometry, local BSA, every training branch, and optionally a real MAT input."""

import argparse
from pathlib import Path

import torch
from torch import nn

from csainvnet import CSAInvNet
from csainvnet.interpolation import LocalBSA, warp
from csainvnet.objectives import InterpolationLoss, VGG16Features, ms_ssim_loss
from csainvnet.training import (declutter_step, gan_optimizers, gan_schedule, interpolation_step,
                                inversion_step, joint_step)
from infer import load_lines


def check_bsa():
    block = LocalBSA(1, 3)
    with torch.no_grad():
        for layer in (block.query, block.key, block.value):
            layer.weight.fill_(1)
    source = torch.ones(1, 1, 3, 3)
    neighbor = torch.arange(9).float().reshape_as(source)
    features, flow = block(source, neighbor)
    samples = neighbor[0, 0, :2, :2].flatten()
    weights = samples.softmax(0)
    torch.testing.assert_close(features[0, 0, 0, 0], (weights * samples).sum())
    torch.testing.assert_close(flow[0, :, 0, 0], torch.stack((weights[1]+weights[3], weights[2:].sum())))
    weights = neighbor.flatten().softmax(0)
    torch.testing.assert_close(features[0, 0, 1, 1], (weights * neighbor.flatten()).sum())
    shift = torch.zeros(1, 2, 3, 3)
    shift[:, 0] = 1
    torch.testing.assert_close(warp(neighbor, shift)[..., 1:], neighbor[..., :-1])
    torch.testing.assert_close(ms_ssim_loss(neighbor, neighbor), torch.tensor(0.))


def check_pipeline(x, device):
    model = CSAInvNet().eval().to(device)
    x = x.to(device)
    with torch.inference_mode():
        result = model(x, frame_batch=2, return_stages=True)
    shape = (x.size(0), 3, x.size(2)*2-1, *x.shape[-2:])
    assert len(result["logits"]) == 4
    assert all(tuple(z.shape) == shape and z.isfinite().all() for z in result["logits"])
    assert torch.equal(result["dense"][:, :, ::2], x)
    assert result["clean"].shape == result["dense"].shape and result["clean"].isfinite().all()
    probs = result["probabilities"]
    torch.testing.assert_close(probs.sum(1), torch.ones_like(probs[:, 0]))
    print("Default model:", sum(p.numel() for p in model.parameters()), "parameters")
    print("Acquired -> clean -> probabilities:", tuple(x.shape), tuple(result["clean"].shape), shape)


def check_training(device, vgg_weights):
    # Same topology as the defaults with narrower channels to keep CPU checks practical.
    model = CSAInvNet(inverter_width=2, interpolation_width=4, depths=(1, 1),
                      generator_width=8, mask_width=4).to(device)
    loss_i = InterpolationLoss().to(device)
    if vgg_weights:
        features = VGG16Features(vgg_weights).to(device)
    else:
        from torchvision.models.vgg import cfgs, make_layers
        features = make_layers(cfgs["D"])[:16].to(device).eval().requires_grad_(False)
        print("VGG-16 relu3_3 uses random test weights for the gradient check")
    dense = torch.rand(1, 1, 5, 64, 64, device=device)
    labels = torch.randint(0, 3, (1, 5, 64, 64), device=device)
    clean, cluttered = torch.rand_like(dense[:, :, 0]), dense[:, :, 1]
    opt_g, opt_d = gan_optimizers(model.declutter)
    scheduler = gan_schedule(opt_g)
    losses = declutter_step(model.declutter, opt_g, opt_d, cluttered, clean, features)
    scheduler.step()
    assert abs(opt_g.param_groups[0]["lr"] - 0.001*(199/200)) < 1e-12
    with torch.no_grad():
        scores = model.declutter.dn(cluttered.expand(-1, 3, -1, -1))
        assert [z.shape[-1] for z in scores] == [4, 2, 1]

    opt_i = torch.optim.AdamW(model.interpolator.parameters(), lr=1e-4)
    losses["interpolation"] = interpolation_step(model, opt_i, loss_i, *dense[:, :, :3].unbind(2))
    opt_v = torch.optim.Adam(model.inverter.parameters(), lr=1e-4)
    losses["inversion"] = inversion_step(model.inverter, opt_v, dense, labels)
    joint = torch.optim.Adam(model.finetune_groups())
    for group in opt_d.param_groups:
        group["lr"] = 1e-4
    components = (model.interpolator, model.declutter.ucad, model.declutter.gn, model.declutter.gc,
                  model.declutter.dn, model.declutter.dc, model.inverter.encoder, model.inverter.decoder,
                  *model.inverter.heads)
    tracked = [next(c.parameters()) for c in components]
    before = [p.detach().clone() for p in tracked]
    losses.update(joint_step(model, joint, opt_d, dense, labels, clean, cluttered, features, loss_i))
    assert all(v.isfinite().item() for v in losses.values())
    assert all(p.isfinite().all() and not torch.equal(p, old) for p, old in zip(tracked, before))
    print("Stage pretraining and joint update passed, including both GAN domains and all four heads")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mat", type=Path, help="3DInvNet sample, noisy_data stored as [H,W,line]")
    parser.add_argument("--vgg16", type=Path, help="Optional local torchvision ImageNet VGG-16 state_dict")
    args = parser.parse_args()
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    check_bsa()
    if args.mat is None:
        x = torch.rand(1, 1, 8, 33, 35)
    else:
        x, _ = load_lines(args.mat, "noisy_data", 2, "0:15:2", (-9, 9))
    check_pipeline(x, args.device)
    check_training(args.device, args.vgg16)
