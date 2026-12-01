"""Run a trained CSAInvNet on a single GPR cube."""

import argparse
from pathlib import Path

import numpy as np
import torch

from csainvnet import CSAInvNet


def load_lines(path, key, line_axis, lines, amplitude_range):
    if path.suffix.lower() == ".mat":
        from scipy.io import loadmat
        volume = loadmat(path, variable_names=[key])[key]
    elif path.suffix.lower() == ".npy":
        volume = np.load(path, mmap_mode="r", allow_pickle=False)
    else:
        raise ValueError("Input must be a MAT array or a single .npy volume")
    if volume.ndim != 3 or np.iscomplexobj(volume):
        raise ValueError("Expected a real-valued 3-D input array")
    by_line = np.moveaxis(volume, line_axis, 0)
    parts = lines.split(":")
    if len(parts) > 3 or len(parts) < 2:
        raise ValueError("--lines must be a Python slice, e.g. 0:15:2")
    selected = slice(*(int(v) if v else None for v in parts))
    indices = np.arange(len(by_line))[selected]
    if len(indices) < 2 or indices[1] <= indices[0]:
        raise ValueError("Select at least two lines in increasing order")
    data = np.array(by_line[selected], dtype=np.float32, order="C", copy=True)
    lo, hi = amplitude_range
    if not np.isfinite([lo, hi]).all() or hi <= lo or not np.isfinite(data).all():
        raise ValueError("Expected finite amplitudes and a strictly increasing amplitude range")
    # Fixed calibration for every line. Preserve values beyond the nominal range.
    data -= lo
    data /= hi - lo
    return torch.from_numpy(data)[None, None], indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="New .npz output file")
    parser.add_argument("--key", default="noisy_data")
    parser.add_argument("--line-axis", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--lines", default=":", help="Input line selection, e.g. 0:15:2")
    parser.add_argument("--amplitude-range", type=float, nargs=2, metavar=("LOW", "HIGH"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--frame-batch", type=int, default=4)
    parser.add_argument("--permittivities", nargs="+", type=float, help="Physical epsilon_r by class ID")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npz" or args.output.exists():
        parser.error("Specify a new .npz output file")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = CSAInvNet(**checkpoint["config"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(args.device).eval()
    x, indices = load_lines(args.input, args.key, args.line_axis, args.lines, args.amplitude_range)
    with torch.inference_mode():
        probs = model(x.to(args.device), frame_batch=args.frame_batch)[0].cpu().numpy()
    material_id = probs.argmax(0)
    dense_positions = np.linspace(indices[0], indices[-1], 2*len(indices)-1)
    result = dict(probabilities=probs, material_id=material_id, line_positions=dense_positions,
                  source_line_axis=args.line_axis)
    if args.permittivities is not None:
        if len(args.permittivities) != probs.shape[0] or not np.isfinite(args.permittivities).all():
            parser.error("Provide one finite permittivity for each material class")
        values = np.asarray(args.permittivities, dtype=np.float32)
        result.update(permittivity=values[material_id], class_permittivities=values)
    with args.output.open("xb") as out:
        np.savez_compressed(out, **result)
    print(f"{args.output}  probabilities={probs.shape}  grid=(line, H, W)")


if __name__ == "__main__":
    main()
