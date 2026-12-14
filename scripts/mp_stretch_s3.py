"""Project 1 stretch goal S3 (MIXPREC_PLAN.md MP8): CIFAR-10 27-configuration search.

1. QAT for every configuration (ml/mp/cifar_mp.py, cached checkpoints), integer test accuracy on
   all 10,000 CIFAR-10 test images (int_mp).
2. Cycles per inference at N_ARR = 8 for each configuration from model/cycle_model.mp_layer_perf
   over the network's four layers (host/tiling.py issues conv1 and conv2 as two sub-GEMMs each at
   every width: at 8 bits they do not fit the default buffers, and the split is sized on the
   unpacked K, so the 4- and 2-bit layers are split too although their packed operands would fit);
   the accuracy-versus-cycles Pareto front.
3. RTL check: the first 20 test images at N_ARR = 8 with BRICK for 2 configurations, 4/4/4 and the
   front configuration with the fewest cycles other than 8/8/8 and 4/4/4; every layer, the logits
   and predictions must equal int_mp, and RTL cycles must equal the model.
Writes results/mp_stretch_s3.json.
"""
import argparse
import json

from host import run_network
from ml.cifar import cifar_uint8
from ml.mp import cifar_mp, int_mp
from model.cycle_model import mp_layer_perf
from scripts.fmt import num, rnd
from scripts.mp_pareto import front

OUT = "results/mp_stretch_s3.json"
N = 8
RTL_IMAGES = 20


def dims(npz):
    params = int_mp.layer_params(npz)
    x, _ = cifar_uint8(False)
    _, ref = int_mp.run_network(params, x[:1], return_layers=True)
    return [(p["name"], int(ref[p["name"]]["A"].shape[1]), int(p["cout"]), int(ref[p["name"]]["A"].shape[2]),
             bool(p["raw"])) for p in params]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", type=int, default=0)
    args = ap.parse_args()
    confs, raw = cifar_mp.run_all(force=bool(args.force), log_fn=lambda s: print(s, flush=True))
    dm = dims(f"{cifar_mp.EXDIR}/cfg_888.npz")
    for k, c in confs.items():
        c["cycles_N8"] = sum(mp_layer_perf(M, Nn, K, N, bits=b, raw=r)["cycles"]
                             for (_, M, Nn, K, r), b in zip(dm, c["layer_widths"]))
        c["gemms_per_inference"] = sum(mp_layer_perf(M, Nn, K, N, bits=b, raw=r)["gemms"]
                                       for (_, M, Nn, K, r), b in zip(dm, c["layer_widths"]))
    keys = list(confs)
    fr_idx = front([(confs[k]["cycles_N8"], confs[k]["test_acc"]) for k in keys])
    fr = sorted((keys[i] for i in fr_idx), key=lambda k: confs[k]["cycles_N8"])
    for k in keys:
        confs[k]["on_front"] = k in fr
    pick = next((k for k in fr if k not in ("888", "444")), "222")
    x, y = cifar_uint8(False)
    rtl = {}
    for k in ("444", pick):
        c = confs[k]
        s = run_network.run(N, RTL_IMAGES, npz=f"{cifar_mp.EXDIR}/cfg_{k}.npz", images=x[:RTL_IMAGES],
                            labels=y[:RTL_IMAGES], cfg=tuple(c["layer_widths"]), rtl_params={"MP_IMPL": 2},
                            name=f"mp_s3_cifar_{k}")
        model = sum(mp_layer_perf(l["M"], l["N"], l["K"], N, bits=l["bits"], raw=bool(l["mode"] & 2))["cycles"]
                    for l in s["layers"])
        rtl[k] = {"pass": s["pass"], "layers_bitexact": s["layers_bitexact"], "logits_match": s["logits_match"],
                  "predictions_match": s["predictions_match"], "rtl_correct_on_sample": s["rtl_correct_on_sample"],
                  "cycles_per_inference": s["per_inference"]["cycles"], "model_cycles": model,
                  "model_exact": s["per_inference"]["cycles"] == model}
        print(f"  S3 RTL {k}: {s['logits_match']}/{RTL_IMAGES} logits match, cycles {s['per_inference']['cycles']} "
              f"(model {model})", flush=True)
    ok = all(r["pass"] and r["model_exact"] for r in rtl.values())
    u = {k: confs[k] for k in ("888", "444", "222")}
    res = {"id": "S3", "status": "done" if ok else "failed", "pass": ok,
           "mapping": "cfg b1/b2/b3 -> conv1 b1, conv2 = conv3 b2, fc b3",
           "network": "Project B S3 CifarNet (conv 3-16-32-32, FC 512-10), QAT from its FP32 checkpoint",
           "calib_raw_p9999": raw, "n_arr": N, "front_N8": fr, "rtl_images": RTL_IMAGES, "rtl": rtl,
           "configs": confs,
           "summary": f"8/8/8 {rnd(u['888']['test_acc'], 2)}% at {num(u['888']['cycles_N8'])} cycles, 4/4/4 "
                      f"{rnd(u['444']['test_acc'], 2)}% at {num(u['444']['cycles_N8'])}, 2/2/2 "
                      f"{rnd(u['222']['test_acc'], 2)}% at {num(u['222']['cycles_N8'])} (N_ARR = 8, model); "
                      f"front: {', '.join('/'.join(k) for k in fr)}; RTL bit-exact on "
                      + ", ".join(f"{r['logits_match']}/{RTL_IMAGES} images ({k})" for k, r in rtl.items())}
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print(f"mp-stretch-s3: {res['summary']} -> {'PASS' if ok else 'FAIL'} -> {OUT}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
