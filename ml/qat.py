"""Fake-quantised network (PyTorch) and quantisation-aware training.

QNet mirrors the integer scheme of PROJECT_B_PLAN.md section 2.2 in floating point:
input round(x*127)/127, per-channel symmetric weights (scale max|w|/qmax_w, recomputed from the
current weights), per-tensor activations with fixed calibrated scales, clamp to [0, 127] after
each ReLU. Rounding uses a straight-through estimator. It serves two purposes:
  - the fake-quant model whose predictions are compared with int_ref (Phase 2 agreement)
  - QAT: 2 epochs at lr 1e-4, after which ml/quantize.build re-derives the integer parameters
    with the same activation scales.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.data import loader
from ml.model import evaluate


class _RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


def fq_act(x, s, lo, hi):
    return torch.clamp(_RoundSTE.apply(x / s), lo, hi) * s


def fq_weight(w, qmax):
    s = w.detach().abs().flatten(1).max(1).values.clamp(min=1e-12) / qmax
    s = s.reshape((-1,) + (1,) * (w.dim() - 1))
    return torch.clamp(_RoundSTE.apply(w / s), -qmax, qmax) * s


class QNet(nn.Module):
    def __init__(self, net, act_scales, qmax_w=127):
        super().__init__()
        self.net = net
        self.s1 = float(act_scales["conv1"])
        self.s2 = float(act_scales["conv2"])
        self.qmax_w = qmax_w

    def forward(self, x):
        n = self.net
        x = fq_act(x, 1.0 / 127.0, 0, 127)
        x = F.conv2d(x, fq_weight(n.conv1.weight, self.qmax_w), n.conv1.bias)
        x = F.max_pool2d(fq_act(x, self.s1, 0, 127), 2)      # clamp at 0 is the ReLU
        x = F.conv2d(x, fq_weight(n.conv2.weight, self.qmax_w), n.conv2.bias)
        x = F.max_pool2d(fq_act(x, self.s2, 0, 127), 2)
        return F.linear(x.flatten(1), fq_weight(n.fc.weight, self.qmax_w), n.fc.bias)


@torch.no_grad()
def predict(qnet, x):
    """Fake-quant predictions on CPU for a float tensor batch [n, 1, 28, 28]."""
    qnet.eval()
    return torch.cat([qnet(x[i:i + 1000]).argmax(1) for i in range(0, len(x), 1000)])


def train_qat(net, act_scales, qmax_w=127, epochs=2, lr=1e-4, device=torch.device("cpu"), seed=0,
              mask=None, log=None):
    """QAT in place on net (FP32 weights). mask: optional {param name: 0/1 tensor} kept applied
    after every step (for pruned networks). Returns net (on CPU)."""
    torch.manual_seed(seed)
    q = QNet(net, act_scales, qmax_w).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    tl = loader(True, batch=64, shuffle=True, seed=seed)
    test = loader(False, batch=1000)
    for ep in range(epochs):
        q.train()
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(q(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if mask is not None:
                with torch.no_grad():
                    for k, p in net.named_parameters():
                        if k in mask:
                            p.mul_(mask[k].to(p.device))
        q.cpu()
        acc = evaluate(q, test)
        q.to(device)
        if log is not None:
            log.append({"epoch": ep + 1, "lr": lr, "fakequant_test_acc": acc})
    net.cpu()
    return net
