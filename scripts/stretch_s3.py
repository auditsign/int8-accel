"""Stretch goal S3: a CIFAR-10 workload on the unchanged accelerator (N_ARR = 8, default parameters).

The network, training and quantisation are in ml/cifar.py (FP32 and int_ref INT8 accuracy on the
10,000 test images, results/cifar_model.json). This script runs the first 20 CIFAR-10 test images
through the RTL with host/run_network.py (the same host flow as MNIST: host im2col, tiling when a
buffer is too small, RTL output chained into the next layer), requires every layer's A, C and pooled
output and the logits to equal int_ref bit for bit, and checks the per-layer cycles, stalls, MACs,
bytes and bus words against model/cycle_model.layer_perf exactly.

Writes results/stretch_s3.json (and the full run in build/stretch_s3/net.json).
"""
import json
import os

from host.run_network import run
from ml.cifar import NPZ, OUT as MODEL_JSON, cifar_uint8
from model.cycle_model import MODE_RAW, layer_perf
from scripts.fmt import fl

N_ARR = 8
N_IMAGES = 20
KEYS = ("cycles", "mac_active", "stalls", "bytes_a", "bytes_b", "bytes_p", "bytes_c", "bus_words")


def main():
    with open(MODEL_JSON) as f:
        acc = json.load(f)
    x, y = cifar_uint8(False)
    s = run(N_ARR, N_IMAGES, npz=NPZ, name="s3_N8", images=x, labels=y)
    os.makedirs("build/stretch_s3", exist_ok=True)
    with open("build/stretch_s3/net.json", "w") as f:
        json.dump(s, f, indent=1)
    layers, model_exact = [], True
    for lay in s["layers"]:
        p = layer_perf(lay["M"], lay["N"], lay["K"], N_ARR, raw=bool(lay["mode"] & MODE_RAW))
        ex = all(p[k] == lay[k] for k in KEYS)
        model_exact &= ex
        layers.append({"name": lay["name"], "M": lay["M"], "N": lay["N"], "K": lay["K"],
                       "gemms": lay["gemms_per_image"], "cycles": lay["cycles"], "macs": lay["macs"],
                       "utilisation": lay["utilisation"],
                       "bitexact_images": min(lay["A_exact"], lay["C_exact"], lay["out_exact"]),
                       "model_exact": ex})
    pi = s["per_inference"]
    ok = bool(s["pass"] and model_exact)
    res = {
        "id": "S3", "name": "CIFAR-10 workload", "status": "done" if ok else "failed", "pass": ok,
        "network": "conv 3->16 3x3, ReLU, maxpool; conv 16->32 3x3, ReLU, maxpool; conv 32->32 3x3, "
                   "ReLU; FC 512->10 (raw INT32 logits); no padding; input round(x * 127)",
        "fp32_test_acc": acc["fp32_test_acc"], "int8_test_acc": acc["int8_test_acc"],
        "test_images_accuracy": acc["test_images"], "int8_accuracy_from": "int_ref on the full test set",
        "n_arr": N_ARR, "rtl_images": N_IMAGES, "sim": s["sim"],
        "rtl_logits_match": s["logits_match"], "rtl_predictions_match": s["predictions_match"],
        "rtl_correct_on_sample": s["rtl_correct_on_sample"],
        "per_inference": {"cycles": pi["cycles"], "macs": pi["macs"], "utilisation": pi["utilisation"],
                          "bus_words": pi["bus_words"]},
        "model_exact": bool(model_exact), "layers": layers,
        "latency_note": "accelerator cycles only (START to DONE per GEMM); host im2col, pooling and "
                        "bus transfers are not included",
        "summary": (f"FP32 {fl(acc['fp32_test_acc'], 2)}% / INT8 {fl(acc['int8_test_acc'], 2)}% on 10,000 test images; "
                    f"RTL N_ARR=8 bit-exact on {s['logits_match']}/{N_IMAGES} images, "
                    f"{pi['cycles']} cycles/inference, utilisation {fl(100 * pi['utilisation'], 1)}%, "
                    f"cycle model {'exact' if model_exact else 'NOT exact'}"),
    }
    with open("results/stretch_s3.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"stretch S3: {'PASS' if ok else 'FAIL'}: {res['summary']} -> results/stretch_s3.json")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
