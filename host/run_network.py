"""Whole-network MNIST inference on the accelerator RTL, compared layer by layer with int_ref.

For each layer, every image gets its own GEMM command(s) (M = that image's im2col rows; split by
host/tiling.py only if a buffer is too small). All images of a layer run in one parallel batch
of simulations; the host then reshapes and max-pools the RTL output (int_ref.maxpool2) and that
RTL-derived tensor is the next layer's input. Each layer's A operand, C output (y) and pooled
output must equal int_ref's, and the final logits and predictions must equal int_ref.run_network.

Performance per image and layer comes from the PERF registers (cycles, MAC_ACTIVE, STALLS) and
the driver's byte counts (A, B, P written; C read). Bytes and bus words count each image as
loading its own weights and parameters.

Project 1 (MIXPREC_PLAN.md MP4): with cfg = (b1, b2, b3) the network is the mixed-precision export
build/mp/export/cfg_<b1b2b3>.npz and the reference is ml/mp/int_mp.run_network. Each layer runs at
PREC = its width (the driver lane-packs A and B along K) and, for ReLU layers, OUT_PREC = the next
layer's width; the host unpacks nothing (C is read as INT8 values), pools, and the next layer's
operand is packed again by the driver. The simulator needs MP_IMPL != 0 (rtl_params).

Usage: run_network.py --n-arr 8 --images 200 [--sim icarus] [--cfg 4,4,4 --mp-impl BRICK]
At the acceptance counts (200 images for N_ARR = 8, 50 for 4 and 16) the run publishes
results/net_N<n>.json. Any other count is a regression run: it writes build/net_N<n>/regress.json
and must reproduce the committed file's per-layer cycles, MACs, stalls and bytes, and the
committed predictions and bit-exact flags of the same images.
"""
import argparse
import json
import os
import sys

import numpy as np

from host import im2col
from host.driver import MODE_RAW, MODE_RELU, GemmSpec, run_gemms
from host.tiling import assemble, split_gemm
from ml import int_ref
from ml.data import mnist

NPZ = "build/export/mnist_int8.npz"
NET_FULL = {4: 50, 8: 200, 16: 50}     # acceptance image counts (PROJECT_B_PLAN Phase 5)


def layer_mode(p):
    return (MODE_RAW if p["raw"] else 0) | (MODE_RELU if p["relu"] else 0)


def mp_npz(cfg):
    return "build/mp/export/cfg_{}{}{}.npz".format(*cfg)


def run(n_arr, n_images, sim="verilator", npz=NPZ, words=None, name=None, images=None, labels=None,
        rtl_params=None, cfg=None, axm=None, axks=None, loa=None):
    """images / labels: uint8 inputs [n, (C,) H, W] and labels of another dataset (stretch goal S3);
    by default the first n_images MNIST test images. rtl_params: RTL parameters (stretch goals), None
    for the Project B defaults. cfg: Project 1 layer widths (b1, b2, b3); None for Project B.
    axm (Project 3): the PE multiplier (ml/ax/cores.NAMES); the reference is ml/ax/int_ax with its
    product table, and AXM is added to rtl_params. axks: per-layer AXK codes (MODE[7:6]) for DRUM_RC,
    written with each layer's GEMMs; the reference uses each layer's k.
    loa (Project 3 stretch goal S2, with axm): the PEs' LOA accumulator low bits; the reference is
    ml/ax/loa (the caller sets AX_LOA in rtl_params)."""
    if cfg is not None:
        from ml.mp import int_mp
        cfg = tuple(cfg)
        npz = mp_npz(cfg) if npz == NPZ else npz
        params = int_mp.layer_params(npz, cfg)
    else:
        params = int_ref.layer_params(npz)
    if images is None:
        ds = mnist(False)
        imgs = ds.data.numpy()[:n_images]
        labels = ds.targets.numpy()[:n_images].astype(np.int64)
    else:
        imgs, labels = np.asarray(images)[:n_images], np.asarray(labels, dtype=np.int64)[:n_images]
    if axm is not None:
        from ml.ax import cores, int_ax
        from host.driver import ax_params
        axks = list(axks) if axks is not None else [0] * len(params)
        ks = [cores.AXK_K[c] for c in axks] if axm == "DRUM_RC" else None
        rtl_params = ax_params(axm, rtl_params)
    if cfg is not None:
        ref_logits, ref = int_mp.run_network(params, imgs, return_layers=True)
        x = int_mp.quantize_input(imgs, cfg[0])
    elif axm is not None and loa:
        from ml.ax import loa as loa_ref
        assert axm != "DRUM_RC", "LOA reference: fixed multipliers only"
        ref_logits, ref = loa_ref.run_network(params, imgs, cores.table(axm), loa, return_layers=True)
        x = int_ref.quantize_input(imgs)
    elif axm is not None:
        ref_logits, ref = int_ax.run_network(params, imgs, axm, ks, return_layers=True)
        x = int_ref.quantize_input(imgs)
    else:
        ref_logits, ref = int_ref.run_network(params, imgs, return_layers=True)
        x = int_ref.quantize_input(imgs)
    name = name or f"net_N{n_arr}"
    per_image = [{"index": i, "label": int(labels[i]), "layers": []} for i in range(n_images)]
    layer_summ, all_exact = [], True
    for li, p in enumerate(params):
        specs, plan = [], []
        mp = {}
        if axm is not None:
            mp = dict(axk=int(axks[li]))
        if cfg is not None:     # PREC = this layer's width; OUT_PREC = the next layer's (ReLU layers)
            mp = dict(prec=int_mp.PREC[p["bits"]],
                      out_prec=int_mp.OUT_PREC[p["out_bits"]] if p["relu"] and p["out_bits"] else 0)
        for i in range(n_images):
            A, hw = im2col.layer_operand(p, x[i])
            spec = GemmSpec(A=A, B=p["B"], b_q=p["b_q"], m=p["m"], sh=p["sh"], mode=layer_mode(p),
                            tag=f"{p['name']}_i{i}", **mp)
            subs = split_gemm(spec, words, n_arr)
            plan.append((A, hw, [(len(specs) + j, box) for j, (_, box) in enumerate(subs)]))
            specs += [s for s, _ in subs]
        res = run_gemms(specs, n_arr, sim=sim, name=f"{name}_{p['name']}", params=rtl_params)
        outs = []
        exact_a = exact_y = exact_out = 0
        for i, (A, hw, parts) in enumerate(plan):
            ok = all(res[j]["ok"] for j, _ in parts)
            M, N = A.shape[0], p["cout"]
            y = assemble(M, N, [(box, res[j]["C"]) for j, box in parts]) if ok else None
            fmap = im2col.to_fmap(p, y, hw) if ok else None
            out = (im2col.maxpool2(fmap) if p["pool"] else fmap) if ok else None
            r = ref[p["name"]]
            ea = np.array_equal(A, r["A"][i])
            ey = ok and np.array_equal(y, r["y"][i])
            eo = ok and np.array_equal(out, r["out"][i])
            exact_a += ea
            exact_y += ey
            exact_out += eo
            perf = {k: sum(res[j]["perf"].get(k, 0) for j, _ in parts)
                    for k in ("cycles", "mac_active", "stalls", "bytes_a", "bytes_b", "bytes_p",
                              "bytes_c", "bus_words")}
            perf.update(gemms=len(parts), bitexact=bool(ea and ey and eo),
                        result=next((res[j]["result"] for j, _ in parts if not res[j]["ok"]), "RESULT PASS"),
                        inflation=im2col.im2col_inflation(p, x[i], perf["bytes_a"]))
            per_image[i]["layers"].append({"name": p["name"], **perf})
            outs.append(out if ok else np.zeros_like(r["out"][i]))
        x = np.stack(outs)
        M, K = ref[p["name"]]["A"].shape[1:]
        cyc = [im["layers"][-1]["cycles"] for im in per_image]
        lay = {"name": p["name"], "M": int(M), "N": int(p["cout"]), "K": int(K), "mode": layer_mode(p),
               "gemms_per_image": per_image[0]["layers"][-1]["gemms"],
               "A_exact": int(exact_a), "C_exact": int(exact_y), "out_exact": int(exact_out),
               "cycles": int(cyc[0]), "cycles_same_for_all_images": len(set(cyc)) == 1}
        for k in ("mac_active", "stalls", "bytes_a", "bytes_b", "bytes_p", "bytes_c", "bus_words", "inflation"):
            lay[k] = per_image[0]["layers"][-1][k]
        lay["macs"] = int(M) * int(p["cout"]) * int(K)
        lay["utilisation"] = lay["mac_active"] / (lay["cycles"] * n_arr * n_arr)
        if axm is not None:
            lay.update(axm=axm, axk=int(axks[li]), k=(ks[li] if ks else None))
        if cfg is not None:     # lane peak: n^2 PEs x pairs lanes per PE (MIXPREC_PLAN.md 2.4)
            pairs = 8 // p["bits"]
            lay.update(bits=p["bits"], prec=mp["prec"], out_prec=mp["out_prec"], pairs=pairs,
                       k_steps=-(-int(K) // pairs),
                       lane_utilisation=lay["macs"] / (lay["cycles"] * n_arr * n_arr * pairs))
        layer_summ.append(lay)
        all_exact &= exact_a == exact_y == exact_out == n_images
        print(f"  {p['name']}: M={M} N={p['cout']} K={K}: A {exact_a}/{n_images}, C {exact_y}/{n_images}, "
              f"pooled {exact_out}/{n_images} bit-exact; {lay['cycles']} cycles/image, "
              f"utilisation {100 * lay['utilisation']:.1f}%")
    logits = x.reshape(n_images, -1)
    logits_ok = [bool(np.array_equal(logits[i], ref_logits[i])) for i in range(n_images)]
    pred, ref_pred = logits.argmax(1), ref_logits.argmax(1)
    for i in range(n_images):
        per_image[i].update(pred=int(pred[i]), ref_pred=int(ref_pred[i]), logits_match=logits_ok[i],
                            cycles=sum(l["cycles"] for l in per_image[i]["layers"]))
    tot = lambda k: sum(l[k] for l in layer_summ)
    summary = {
        "n_arr": n_arr, "images": n_images, "sim": sim, "first_test_images": True,
        "layers_bitexact": bool(all_exact), "logits_match": int(sum(logits_ok)),
        "predictions_match": int((pred == ref_pred).sum()),
        "rtl_correct_on_sample": int((pred == labels).sum()),
        "cycles_same_for_all_images": all(l["cycles_same_for_all_images"] for l in layer_summ),
        "pass": bool(all_exact and all(logits_ok) and (pred == ref_pred).all()
                     and all(l["cycles_same_for_all_images"] for l in layer_summ)),
        "per_inference": {
            "cycles": tot("cycles"), "mac_active": tot("mac_active"), "stalls": tot("stalls"),
            "macs": tot("macs"), "utilisation": tot("mac_active") / (tot("cycles") * n_arr * n_arr),
            "bytes_a": tot("bytes_a"), "bytes_b": tot("bytes_b"), "bytes_p": tot("bytes_p"),
            "bytes_c": tot("bytes_c"), "bus_words": tot("bus_words"),
            "note": "accelerator cycles only (host im2col/pooling not included); bytes/bus words "
                    "count every image loading its own A, B and P and reading its C",
        },
        "layers": layer_summ, "per_image": per_image,
    }
    return summary


def regress_check(s, committed):
    """Per-layer PERF and bytes, and the per-image predictions/flags, must equal the committed run."""
    keys = ("M", "N", "K", "mode", "gemms_per_image", "cycles", "mac_active", "stalls", "bytes_a",
            "bytes_b", "bytes_p", "bytes_c", "bus_words")
    same_layers = all(all(a[k] == b[k] for k in keys) for a, b in zip(s["layers"], committed["layers"]))
    same_images = all(a["pred"] == b["pred"] and a["logits_match"] == b["logits_match"]
                      and [l["bitexact"] for l in a["layers"]] == [l["bitexact"] for l in b["layers"]]
                      for a, b in zip(s["per_image"], committed["per_image"]))
    return same_layers, same_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-arr", type=int, required=True)
    ap.add_argument("--images", type=int, default=200)
    ap.add_argument("--sim", default="verilator", choices=["verilator", "icarus"])
    ap.add_argument("--cfg", default=None, help="Project 1: layer widths b1,b2,b3")
    ap.add_argument("--mp-impl", default="BRICK", choices=["MUX", "BRICK"])
    args = ap.parse_args()
    if args.cfg:
        cfg = tuple(int(b) for b in args.cfg.split(","))
        s = run(args.n_arr, args.images, args.sim, cfg=cfg,
                rtl_params={"MP_IMPL": {"MUX": 1, "BRICK": 2}[args.mp_impl]})
        out = "build/mp/net_N{}_{}_cfg_{}{}{}.json".format(args.n_arr, args.mp_impl, *cfg)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            json.dump(s, f, indent=1)
        print(f"net N_ARR={args.n_arr} {args.mp_impl} cfg {args.cfg}: {s['logits_match']}/{s['images']} logits, "
              f"{s['predictions_match']}/{s['images']} predictions match int_mp, every layer "
              f"{'bit-exact' if s['layers_bitexact'] else 'NOT bit-exact'}; "
              f"{s['per_inference']['cycles']} cycles/inference -> {'PASS' if s['pass'] else 'FAIL'}")
        sys.exit(0 if s["pass"] else 1)
    s = run(args.n_arr, args.images, args.sim)
    publish = args.sim == "verilator" and args.images == NET_FULL.get(args.n_arr)
    if publish:
        out = f"results/net_N{args.n_arr}.json"
    else:
        out = f"build/net_N{args.n_arr}/regress.json"
        with open(f"results/net_N{args.n_arr}.json") as f:
            committed = json.load(f)
        same_layers, same_images = regress_check(s, committed)
        s["regress"] = {"same_layer_perf_as_committed": same_layers,
                        "same_images_as_committed": same_images}
        s["pass"] = bool(s["pass"] and same_layers and same_images)
        print(f"  regression: per-layer cycles/MACs/stalls/bytes {'identical' if same_layers else 'DIFFERENT'}, "
              f"predictions and bit-exact flags {'identical' if same_images else 'DIFFERENT'} "
              f"vs committed results/net_N{args.n_arr}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(s, f, indent=1)
    pi = s["per_inference"]
    print(f"net N_ARR={args.n_arr}: {s['logits_match']}/{s['images']} logits and "
          f"{s['predictions_match']}/{s['images']} predictions match int_ref, every layer "
          f"{'bit-exact' if s['layers_bitexact'] else 'NOT bit-exact'}; {pi['cycles']} cycles/inference, "
          f"utilisation {100 * pi['utilisation']:.1f}% -> {'PASS' if s['pass'] else 'FAIL'}")
    sys.exit(0 if s["pass"] else 1)


if __name__ == "__main__":
    main()
