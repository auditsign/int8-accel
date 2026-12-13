"""FP32 MNIST CNN from PROJECT_B_PLAN.md section 2.1.

conv1 8x3x3 (no pad) + ReLU -> maxpool 2 -> conv2 16x3x3 + ReLU -> maxpool 2 -> fc 400->10.
The flatten before fc is channel-major (C, H, W), the PyTorch default; the integer
reference and the host driver use the same order.
"""
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CKPT = "ml/checkpoints/mnist_fp32.pt"


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3)
        self.conv2 = nn.Conv2d(8, 16, 3)
        self.fc = nn.Linear(400, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)   # 8x26x26 -> 8x13x13
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)   # 16x11x11 -> 16x5x5 (floor)
        return self.fc(x.flatten(1))


def seed_all(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device():
    """MPS when available (training only), else CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_fp32(path=CKPT):
    net = Net()
    net.load_state_dict(torch.load(path, map_location="cpu"))
    net.eval()
    return net


@torch.no_grad()
def evaluate(net, loader, device=torch.device("cpu")):
    """Top-1 accuracy in percent."""
    net.eval()
    correct = total = 0
    for x, y in loader:
        pred = net(x.to(device)).argmax(1).cpu()
        correct += (pred == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total
