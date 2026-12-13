"""Phase 2 driver: PTQ (QAT if needed), integer-reference accuracy, export.

Writes build/export/mnist_int8.npz (every integer tensor and parameter, read by
int_ref.layer_params) and results/quant_mnist.json (summary).

Accuracy policy (PROJECT_B_PLAN.md section 2.2 / 7): PTQ first; if the INT8 integer reference is
more than 0.5 points below FP32, run QAT (2 epochs, lr 1e-4) and re-derive; if still short, use
the 99.9th percentile for calibration. A QAT checkpoint is committed so re-runs are reproducible.
"""
import json
import os

import numpy as np
import torch

from ml import int_ref
from ml.data import loader, mnist
from ml.model import evaluate, load_fp32, pick_device
from ml.qat import QNet, predict, train_qat
from ml.quantize import PCT, build, calib_images, calibrate

NPZ = "build/export/mnist_int8.npz"
OUT = "results/quant_mnist.json"
QAT_CKPT = "ml/checkpoints/mnist_int8_qat.pt"
MAX_DROP = 0.5


def test_set():
    ds = mnist(False)
    return ds.data.numpy(), ds.targets.numpy().astype(np.int64)


def int_accuracy(arrays, imgs, labels):
    logits = int_ref.run_network(int_ref.layer_params(arrays), imgs)
    pred = logits.argmax(axis=1)
    return 100.0 * float((pred == labels).mean()), pred


def evaluate_params(net, scales, imgs, labels):
    arrays, notes = build(net, scales)
    acc, pred = int_accuracy(arrays, imgs, labels)
    fq_pred = predict(QNet(net, scales), torch.from_numpy(imgs).float().div(255.0)[:, None]).numpy()
    agree = 100.0 * float((fq_pred == pred).mean())
    fq_acc = 100.0 * float((fq_pred == labels).mean())
    return arrays, notes, acc, agree, fq_acc


def main():
    torch.manual_seed(0)
    imgs, labels = test_set()
    fp32 = load_fp32()
    fp32_acc = evaluate(fp32, loader(False, batch=1000))
    calib = calib_images()
    info = {"fp32_test_acc": fp32_acc, "calibration": f"first 1,000 training images, P{PCT} of |post-ReLU conv output|"}

    scales = calibrate(fp32, calib)
    arrays, notes, acc, agree, fq_acc = evaluate_params(fp32, scales, imgs, labels)
    info["ptq"] = {"int8_test_acc": acc, "drop": fp32_acc - acc, "fakequant_agreement": agree,
                   "fakequant_test_acc": fq_acc, "act_scales": scales}
    method = "ptq"
    print(f"quant: FP32 {fp32_acc:.2f}%  INT8 PTQ {acc:.2f}%  (fake-quant agreement {agree:.2f}%)")

    if fp32_acc - acc > MAX_DROP:
        method = "qat"
        net = load_fp32()
        if os.path.exists(QAT_CKPT):
            ck = torch.load(QAT_CKPT, map_location="cpu")
            net.load_state_dict(ck["state_dict"])
            scales = ck["act_scales"]
            qlog = ck.get("log", [])
            print(f"quant: reusing {QAT_CKPT}")
        else:
            qlog = []
            train_qat(net, scales, device=pick_device(), log=qlog)
            torch.save({"state_dict": net.state_dict(), "act_scales": scales, "log": qlog}, QAT_CKPT)
        arrays, notes, acc, agree, fq_acc = evaluate_params(net, scales, imgs, labels)
        info["qat"] = {"int8_test_acc": acc, "drop": fp32_acc - acc, "fakequant_agreement": agree,
                       "fakequant_test_acc": fq_acc, "act_scales": scales, "log": qlog}
        print(f"quant: INT8 QAT {acc:.2f}%  (agreement {agree:.2f}%)")
        if fp32_acc - acc > MAX_DROP:
            method = "qat_p99.9"
            scales = calibrate(net, calib, pct=99.9)
            arrays, notes, acc, agree, fq_acc = evaluate_params(net, scales, imgs, labels)
            info["qat_p99.9"] = {"int8_test_acc": acc, "drop": fp32_acc - acc,
                                 "fakequant_agreement": agree, "act_scales": scales}

    params = int_ref.layer_params(arrays)
    info.update({
        "method": method, "int8_test_acc": acc, "drop_points": fp32_acc - acc,
        "fakequant_agreement": agree, "pass": fp32_acc - acc <= MAX_DROP, "clamp_notes": notes,
        "layers": [{
            "name": p["name"], "m_min": int(p["m"].min()), "m_max": int(p["m"].max()),
            "sh_min": int(p["sh"].min()), "sh_max": int(p["sh"].max()),
            "b_q_absmax": int(np.abs(p["b_q"]).max()), "w_absmax": int(np.abs(p["w"]).max()),
            "s_in": p["s_in"], "s_out": None if p["raw"] else p["s_out"],
            "acc_bound": int_ref.acc_bound(p), "acc_bound_ok": int_ref.acc_bound(p) < (1 << 31),
        } for p in params],
    })
    os.makedirs(os.path.dirname(NPZ), exist_ok=True)
    np.savez(NPZ, **arrays)
    with open(OUT, "w") as f:
        json.dump(info, f, indent=2)
    print(f"quant: method {method}, INT8 {acc:.2f}% (drop {fp32_acc - acc:.2f} points) -> {NPZ}, {OUT}")
    print("quant: " + ("PASS" if info["pass"] else "FAIL"))
    if not info["pass"]:
        os.remove(NPZ)  # never leave a failing export that make would treat as up to date
        raise SystemExit(1)


if __name__ == "__main__":
    main()
