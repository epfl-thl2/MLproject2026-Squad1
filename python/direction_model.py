"""The direction model: a ResNet that looks at the current screen and the one STEP frames earlier.

It outputs the 5 cue classes and, as a side task, the steering angle (cue_angle / ANGLE_SCALE).
decide() turns those outputs into a cue, with the settings stored in the checkpoint ("decision").
"""
import numpy as np
import torch
import torchvision
from PIL import Image
from torch import nn

CLASSES = ["HARD_LEFT", "LEFT", "STRAIGHT", "RIGHT", "HARD_RIGHT"]
SIZE = (128, 96)
STEP = 8
ANGLE_SCALE = 30
EDGES = (8.0, 35.0)  # STRAIGHT below 8 deg, HARD from 35 deg (the build_dataset.py defaults)


def cost_matrix(wrong=5.0):
    # cost[true, said]: 1 per class off on the same side (saying STRAIGHT = staying silent),
    # `wrong` and more for the other side
    k = np.arange(len(CLASSES)) - 2
    gap = np.abs(k[:, None] - k[None, :]).astype(float)
    opposite = k[:, None] * k[None, :] < 0
    return np.where(opposite, wrong + gap - 2, gap).tolist()


DEFAULT_DECISION = {
    "mode": "argmax",           # argmax | cost | angle | blend
    "T": 1.0,                   # temperature applied to the class logits
    "cost": cost_matrix(),      # cost and blend modes
    "thresholds": list(EDGES),  # angle and blend modes: STRAIGHT / HARD limits in degrees
    "blend": 0.0,               # blend mode: weight of the angle output
    "sigma": 3.0,               # blend mode: spread of the predicted angle in degrees
    "hold": 0.3,                # speaking rule (assist.Cues): seconds a turn must last before it is said
    "gap": 1.0,                 # speaking rule: a break this short still counts as the same turn
    "again": 2.0,               # speaking rule: reminder interval while the turn is still needed
}


def soft_targets(angle, edges=EDGES, sigma=3.0):
    """Share of a Gaussian (sigma degrees) around each angle that falls in each class: (..., 5)."""
    angle = torch.as_tensor(angle, dtype=torch.float32)
    straight, hard = edges
    e = torch.tensor([-hard, -straight, straight, hard], dtype=angle.dtype, device=angle.device)
    cdf = torch.special.ndtr((e - angle[..., None]) / sigma)
    zero, one = torch.zeros_like(cdf[..., :1]), torch.ones_like(cdf[..., :1])
    return torch.cat([zero, cdf, one], -1).diff(dim=-1)


def combine(a, b, T=1.0):
    """Outputs for a screen (a) and for its mirror (b) -> class probabilities and angle in degrees."""
    k = len(CLASSES)
    a, b = a.float(), b.float()
    # the mirrored screen has mirrored classes and the opposite angle
    p = ((a[:, :k] / T).softmax(1) + (b[:, :k] / T).softmax(1).flip(1)) / 2
    return p, (a[:, k] - b[:, k]) / 2 * ANGLE_SCALE


def decide(p, angle, decision=None):
    """Cue index for probabilities p (..., 5) and angles in degrees (...)."""
    d = {**DEFAULT_DECISION, **(decision or {})}
    p, angle = np.asarray(p, float), np.asarray(angle, float)
    if d["mode"] == "argmax":
        return p.argmax(-1)
    if d["mode"] == "angle":
        straight, hard = d["thresholds"]
        return np.digitize(angle, [-hard, -straight, straight, hard])
    if d["mode"] == "blend":
        q = soft_targets(angle, d["thresholds"], d["sigma"]).double().numpy()
        p = (1 - d["blend"]) * p + d["blend"] * q
    elif d["mode"] != "cost":
        raise ValueError(f"unknown decision mode {d['mode']!r}")
    # the cue with the lowest expected cost
    return (p @ np.asarray(d["cost"], float)).argmin(-1)


def load_image(path):
    return np.array(Image.open(path).convert("RGB").resize(SIZE, Image.BILINEAR))


def to_input(now, before):
    # two uint8 (B, H, W, 3) batches -> one float (B, 6, H, W) batch in [0, 1]
    return torch.cat([now, before], -1).permute(0, 3, 1, 2).float() / 255


class DirectionNet(nn.Module):
    def __init__(self, arch="resnet18", pretrained=False):
        super().__init__()
        self.arch = arch
        self.net = getattr(torchvision.models, arch)(weights="DEFAULT" if pretrained else None)
        w = self.net.conv1.weight.data
        self.net.conv1 = nn.Conv2d(6, 64, 7, 2, 3, bias=False)
        self.net.conv1.weight.data = torch.cat([w, w], 1) / 2
        self.net.fc = nn.Linear(self.net.fc.in_features, len(CLASSES) + 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406] * 2).view(1, 6, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225] * 2).view(1, 6, 1, 1))
        self.decision = dict(DEFAULT_DECISION)

    def forward(self, x):
        return self.net((x - self.mean) / self.std)

    def outputs(self, x, T=1.0):
        # class probabilities and steering angle (degrees), each averaged with the mirrored screen
        return combine(self(x), self(x.flip(3)), T)

    def probs(self, x, T=1.0):
        return self.outputs(x, T)[0]


def save(model, path, **info):
    state = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "arch": model.arch, "classes": CLASSES, "size": SIZE, "step": STEP, **info}, path)


def load(path, device):
    ckpt = torch.load(path, map_location="cpu")
    model = DirectionNet(ckpt.get("arch", "resnet18"))
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt["model"].items()})
    # checkpoints from before the decision settings: plain argmax, as they were used
    model.decision = {**DEFAULT_DECISION, **ckpt.get("decision", {})}
    return model.to(device).eval()
