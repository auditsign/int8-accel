"""Project 3 full-network RTL inference (APPROX_PLAN.md AX4 step 3, AX-O5).

For each multiplier, host/run_network.run on the first IMAGES MNIST test images at N_ARR = 8 with
AXM set and that multiplier's fine-tuned integer parameters (build/ax/export/<AXM>.npz, from
`make ax-train`). Every layer's A operand, C output and pooled output, and the logits and
predictions, must equal ml/ax/int_ax with the multiplier's product table. Per-layer RTL cycles must
equal Project B's committed results/net_N8.json (the multiplier does not change the timing).
DRUM_RC runs with AXK = 10 (k = 4) in every layer and DRUM4's fine-tuned parameters (its per-layer
configurations are AX5's). Writes results/ax_net.json under "multipliers" (other keys are kept).

--rc (AX5): the 5 DRUM_RC configurations picked by ml/ax/rc_search.py, each with its own fine-tuned
parameters and the host setting AXK per layer; stored under "rc_points".
"""
import argparse
import json
import os

from host import run_network
from ml.ax import cores

OUT = "results/ax_net.json"
EXDIR = "build/ax/export"
PB_NET = "results/net_N8.json"
RC_SEARCH = "results/ax_rc_search.json"
DRUM_RC_AXKS = (2, 2, 2)


def run_config(axm, npz, axks, images, n_arr=8, name=None):
    """One configuration: summary entry (and the run_network summary's pass flag)."""
    s = run_network.run(n_arr, images, npz=npz, axm=axm, axks=list(axks), name=name)
    pb = json.load(open(PB_NET))
    pb_cycles = [l["cycles"] for l in pb["layers"]]
    layers = [{k: l[k] for k in ("name", "M", "N", "K", "axk", "k", "A_exact", "C_exact", "out_exact", "cycles",
                                 "cycles_same_for_all_images", "mac_active", "stalls")} for l in s["layers"]]
    same_cycles = n_arr == 8 and [l["cycles"] for l in layers] == pb_cycles
    n_ok = sum(1 for im in s["per_image"] if im["logits_match"] and all(l["bitexact"] for l in im["layers"]))
    return {"axm": axm, "axks": list(axks), "ks": [cores.AXK_K[c] for c in axks] if axm == "DRUM_RC" else None,
            "npz": npz, "images": images, "pass": bool(s["pass"] and same_cycles and n_ok == images),
            "inferences_bitexact": n_ok, "layers_bitexact": s["layers_bitexact"], "logits_match": s["logits_match"],
            "predictions_match": s["predictions_match"], "rtl_correct_on_sample": s["rtl_correct_on_sample"],
            "cycles_per_inference": s["per_inference"]["cycles"], "cycles_equal_project_b": bool(same_cycles),
            "layers": layers, "predictions": [im["pred"] for im in s["per_image"]]}


def rc_points(images):
    """AX5: the RTL picks of results/ax_rc_search.json, each with its own fine-tuned parameters and
    the host writing each layer's AXK. Stored under "rc_points"."""
    with open(RC_SEARCH) as f:
        rc = json.load(f)
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    pts, ok = {}, True
    for k in rc["rtl_points"]:
        e = rc["entries"][k]
        r = run_config("DRUM_RC", e["export"], e["axks"], images, name=f"ax_rc_{k}")
        r.update(key=k, val_acc_golden=e["val_acc"], test_acc_golden=e["test_acc"], cost_proxy=e["cost_proxy"])
        pts[k] = r
        ok &= r["pass"]
        print(f"  ax-rc {k} (AXK {''.join(str(a) for a in e['axks'])}): {r['inferences_bitexact']}/{images} inferences "
              f"bit-exact layer by layer vs int_ax, {r['rtl_correct_on_sample']} correct; "
              f"{r['cycles_per_inference']} cycles/inference (= Project B: {r['cycles_equal_project_b']})", flush=True)
    d["rc_points"] = pts
    with open(OUT, "w") as f:
        json.dump(d, f, indent=1)
    tot = sum(r["inferences_bitexact"] for r in pts.values())
    print(f"ax-rc-search RTL: {tot}/{images * len(pts)} inferences bit-exact ({len(pts)} configurations) -> "
          f"{'PASS' if ok else 'FAIL'} -> {OUT}")
    if not ok:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=100)
    ap.add_argument("--axm", default=None, help="one multiplier (default: all 9)")
    ap.add_argument("--rc", action="store_true", help="AX5: the DRUM_RC picks of results/ax_rc_search.json")
    args = ap.parse_args()
    if args.rc:
        return rc_points(args.images)
    names = [args.axm] if args.axm else list(cores.NAMES)
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    mult = d.get("multipliers", {})
    ok = True
    for axm in names:
        src = "DRUM4" if axm == "DRUM_RC" else axm
        axks = DRUM_RC_AXKS if axm == "DRUM_RC" else (0, 0, 0)
        e = run_config(axm, os.path.join(EXDIR, f"{src}.npz"), axks, args.images, name=f"ax_net_{axm}")
        e["params_from"] = f"fine-tuned {src}"
        mult[axm] = e
        ok &= e["pass"]
        print(f"  ax-net {axm}: {e['inferences_bitexact']}/{e['images']} inferences bit-exact layer by layer vs int_ax, "
              f"{e['predictions_match']}/{e['images']} predictions match, {e['rtl_correct_on_sample']} correct; "
              f"{e['cycles_per_inference']} cycles/inference (= Project B: {e['cycles_equal_project_b']})", flush=True)
    d["multipliers"] = dict(sorted(mult.items(), key=lambda kv: cores.AXM_CODE[kv[0]]))
    d["n_arr"], d["first_test_images"] = 8, True
    with open(OUT, "w") as f:
        json.dump(d, f, indent=1)
    tot = sum(e["images"] for e in d["multipliers"].values())
    good = sum(e["inferences_bitexact"] for e in d["multipliers"].values())
    print(f"ax-net: {good}/{tot} inferences bit-exact ({len(d['multipliers'])} multipliers) -> "
          f"{'PASS' if ok else 'FAIL'} -> {OUT}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
