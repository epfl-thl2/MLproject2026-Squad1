"""Exports a trained direction model to ONNX, so the assistant can run on onnxruntime instead of PyTorch.

The ONNX model takes the two screens as uint8 (1, 96, 128, 3) arrays and returns the class
probabilities, mirror averaging included. Classes, image size and frame step are stored as metadata.
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

import direction_model as dm

ROOT = Path(__file__).resolve().parents[1]


class Probs(nn.Module):
    """Wraps the model so the exported graph does the whole job: raw screens in, probabilities out."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, now, before):
        return self.model.probs(dm.to_input(now, before))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, nargs="?", default=ROOT / "models" / "direction.pt")
    args = ap.parse_args()
    out = args.model.with_suffix(".onnx")

    model = Probs(dm.load(args.model, "cpu")).eval()
    w, h = dm.SIZE
    example = (torch.zeros(1, h, w, 3, dtype=torch.uint8), torch.zeros(1, h, w, 3, dtype=torch.uint8))
    torch.onnx.export(model, example, out, input_names=["now", "before"], output_names=["probs"], dynamo=True)

    onnx_model = onnx.load(out)
    info = torch.load(args.model, map_location="cpu")
    meta = {"classes": ",".join(dm.CLASSES), "size": f"{w}x{h}", "step": str(dm.STEP),
            "horizon": str(info.get("horizon", ""))}
    for k, v in meta.items():
        onnx_model.metadata_props.add(key=k, value=v)
    onnx.save(onnx_model, out)
    out.with_name(out.name + ".data").unlink(missing_ok=True)  # weights are inside the .onnx now

    # check: the ONNX file must give the same answer as PyTorch on random screens
    rng = np.random.default_rng(0)
    now, before = (rng.integers(0, 256, (1, h, w, 3), dtype=np.uint8) for _ in range(2))
    with torch.no_grad():
        want = model(torch.from_numpy(now), torch.from_numpy(before)).numpy()
    got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"now": now, "before": before})[0]
    print(f"written {out} ({out.stat().st_size / 1e6:.1f} MB), largest difference to PyTorch {np.abs(got - want).max():.2e}")


if __name__ == "__main__":
    main()
