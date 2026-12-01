"""Stage-wise CSAInvNet training on normalized B-scans and registered material volumes."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from csainvnet import CSAInvNet
from csainvnet.objectives import InterpolationLoss, VGG16Features, inversion_loss
from csainvnet.training import (declutter_step, gan_optimizers, gan_schedule, interpolation_step,
                                inversion_step, joint_step)


def amplitude(array, ndim):
    if array.ndim != ndim or np.iscomplexobj(array) or not np.isfinite(array).all():
        raise ValueError(f"Expected a real, finite {ndim}-D amplitude array")
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).unsqueeze(0)


class StageDataset(Dataset):
    def __init__(self, root, stage, validation=False):
        self.stage = stage
        self.samples = sorted(root.glob("*.npz"))
        self.domains = {}
        if stage in ("gan", "joint") and not validation:
            for name in ("clean", "cluttered"):
                files = sorted((root / name).glob("*.npy"))
                if not files:
                    raise ValueError(f"No B-scans under {root / name}")
                self.domains[name] = files
        if stage != "gan" and not self.samples:
            raise ValueError(f"No .npz samples in {root}")

    def __len__(self):
        if self.stage == "gan":
            return max(map(len, self.domains.values()))
        return len(self.samples)

    def __getitem__(self, index):
        item = {}
        for name, files in self.domains.items():
            # A clean scan is sampled independently of the cluttered scan / volume.
            j = int(torch.randint(len(files), ()).item()) if name == "clean" else index % len(files)
            item[name] = amplitude(np.load(files[j], allow_pickle=False), 2)
        if self.stage == "gan":
            return item
        with np.load(self.samples[index], allow_pickle=False) as data:
            if self.stage == "interpolate":
                return {k: amplitude(data[k], 2) for k in ("left", "middle", "right")}
            key = "volume" if self.stage == "invert" else "dense"
            item[key] = amplitude(data[key], 3)
            labels = data["labels"]
            if labels.dtype.kind not in "iu" or labels.shape != item[key].shape[1:]:
                raise ValueError(f"{self.samples[index]} requires registered integer class IDs")
            item["labels"] = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64))
        return item


@torch.inference_mode()
def validate(model, loader, device, stage, frame_batch):
    model.eval()
    total, count = 0., 0
    for batch in loader:
        labels = batch["labels"].to(device)
        if stage == "invert":
            logits = model.inverter(batch["volume"].to(device))
        else:
            sparse = batch["dense"][:, :, ::2].to(device)
            logits = model(sparse, frame_batch=frame_batch, return_stages=True)["logits"]
        total += inversion_loss(logits, labels).item() * len(labels)
        count += len(labels)
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("gan", "interpolate", "invert", "joint"))
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--val", type=Path, help="Separate volume validation set")
    parser.add_argument("--out", required=True, type=Path, help="New directory for stage weights")
    parser.add_argument("--init", type=Path, help="Full CSAInvNet checkpoint from the previous stage")
    parser.add_argument("--vimeo", type=Path, help="Compatible Interpolator.state_dict() pretrained on Vimeo-90K")
    parser.add_argument("--scratch-interpolator", action="store_true", help="Run without the paper's Vimeo initialization")
    parser.add_argument("--vgg16", type=Path, help="Local torchvision ImageNet VGG-16 weights")
    parser.add_argument("--classes", type=int, help="Number of material classes for a new model (default 3)")
    parser.add_argument("--epochs", type=int, help="Default 200 for GAN, 120 for interpolation")
    parser.add_argument("--interpolation-lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--frame-batch", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    stage = args.stage
    if args.epochs is None:
        args.epochs = {"gan": 200, "interpolate": 120}.get(stage)
    if not args.epochs or min(args.epochs, args.batch_size, args.frame_batch) < 1:
        parser.error("Supply a positive epoch budget, batch size and frame batch")
    if stage == "invert" and args.val is None:
        parser.error("Inverter pretraining uses a validation set for 30-epoch early stopping")
    if stage in ("interpolate", "joint") and args.init is None:
        parser.error("This stage requires previously trained modules via --init")
    if stage == "interpolate" and bool(args.vimeo) == args.scratch_interpolator:
        parser.error("Choose a compatible --vimeo checkpoint or explicitly use --scratch-interpolator")
    if args.out.exists():
        parser.error("--out must point to a new run directory")
    if args.val and (stage not in ("invert", "joint") or args.val.resolve() == args.train.resolve()):
        parser.error("--val should be a separate validation set for invert or joint")
    torch.manual_seed(args.seed)
    dataset = StageDataset(args.train, stage)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    valid = DataLoader(StageDataset(args.val, stage, validation=True)) if args.val else None
    init = torch.load(args.init, map_location="cpu", weights_only=True) if args.init else None
    config = init["config"] if init else {"classes": args.classes or 3}
    if args.classes is not None and args.classes != config.get("classes", 3):
        parser.error("--classes must match the input checkpoint")
    model = CSAInvNet(**config)
    if init:
        model.load_state_dict(init["model"], strict=True)
        del init
    if stage == "interpolate" and args.vimeo:
        model.interpolator.load_state_dict(torch.load(args.vimeo, weights_only=True, map_location="cpu"), strict=True)
    model.to(args.device)
    schedulers = []
    if stage in ("gan", "joint"):
        perceptual = VGG16Features(args.vgg16).to(args.device)
        if stage == "gan":
            opt_g, opt_d = gan_optimizers(model.declutter)
            schedulers = [gan_schedule(opt) for opt in (opt_g, opt_d)]
        else:
            opt_g = torch.optim.Adam(model.finetune_groups())
            opt_d = torch.optim.Adam([*model.declutter.dn.parameters(),
                                      *model.declutter.dc.parameters()], lr=1e-4)
    if stage in ("interpolate", "joint"):
        interp_loss = InterpolationLoss().to(args.device)
    if stage == "interpolate":
        opt_i = torch.optim.AdamW(model.interpolator.parameters(), lr=args.interpolation_lr)
    if stage == "invert":
        opt_v = torch.optim.Adam(model.inverter.parameters(), lr=1e-4)
        schedulers = [torch.optim.lr_scheduler.StepLR(opt_v, step_size=20, gamma=0.1)]

    args.out.mkdir(parents=True, exist_ok=False)
    best, stale = math.inf, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        if stage == "interpolate":
            model.declutter.eval()
        totals = {}
        for batch in loader:
            x = {k: v.to(args.device) for k, v in batch.items()}
            if stage == "gan":
                losses = declutter_step(model.declutter, opt_g, opt_d, x["cluttered"], x["clean"], perceptual)
            elif stage == "interpolate":
                losses = {"interpolation": interpolation_step(model, opt_i, interp_loss, x["left"],
                                                              x["middle"], x["right"])}
            elif stage == "invert":
                losses = {"inversion": inversion_step(model.inverter, opt_v, x["volume"], x["labels"])}
            else:
                losses = joint_step(model, opt_g, opt_d, x["dense"], x["labels"], x["clean"], x["cluttered"],
                                    perceptual, interp_loss, args.frame_batch)
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.) + value.item() * len(next(iter(x.values())))
        score = validate(model, valid, args.device, stage, args.frame_batch) if valid else None
        averages = {name: value / len(dataset) for name, value in totals.items()}
        if not all(math.isfinite(v) for v in averages.values()) or (score is not None and not math.isfinite(score)):
            raise FloatingPointError(f"Non-finite objective at epoch {epoch}")
        print(f"epoch={epoch} train={averages} validation={score}", flush=True)
        state = dict(config=config, model=model.state_dict(), stage=stage, epoch=epoch)
        filenames = ["last.pt"]
        if score is not None and score < best:
            best, stale = score, 0
            filenames.append("best.pt")
        else:
            stale += 1
        for name in filenames:
            pending = args.out / (name + ".tmp")
            torch.save(state, pending)
            pending.replace(args.out / name)
        for scheduler in schedulers:
            scheduler.step()
        if stage == "invert" and stale >= 30:
            break


if __name__ == "__main__":
    main()
