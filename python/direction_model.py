"""The direction model: a ResNet that looks at the current screen and the one STEP frames earlier.

It outputs the 5 cue classes and, as a side task, the steering angle (cue_angle / 30).
"""
import numpy as np
import torch
import torchvision
from PIL import Image
from torch import nn

CLASSES = ["HARD_LEFT", "LEFT", "STRAIGHT", "RIGHT", "HARD_RIGHT"]
SIZE = (128, 96)
STEP = 8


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

    def forward(self, x):
        return self.net((x - self.mean) / self.std)

    def probs(self, x):
        # average with the mirrored screen, whose classes are mirrored too
        p = self(x)[:, :len(CLASSES)].softmax(1)
        q = self(x.flip(3))[:, :len(CLASSES)].softmax(1).flip(1)
        return (p + q) / 2


def save(model, path, **info):
    state = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "arch": model.arch, "classes": CLASSES, "size": SIZE, "step": STEP, **info}, path)


def load(path, device):
    ckpt = torch.load(path, map_location="cpu")
    model = DirectionNet(ckpt.get("arch", "resnet18"))
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt["model"].items()})
    return model.to(device).eval()
