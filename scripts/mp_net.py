"""Project 1 full-network RTL inference (MIXPREC_PLAN.md MP4).

Runs host/run_network.run with cfg = each of 8/8/8, 4/4/4, 2/2/2 and the 3 Pareto points chosen
by scripts/mp_pareto.select_rtl_points (from results/mp_pareto.json), on the first IMAGES MNIST
test images at N_ARR = 8 with MP_IMPL = BRICK. Every layer's A operand, C output and pooled output,
and the logits and predictions, must equal ml/mp/int_mp; per-layer RTL cycles are compared with
model/cycle_model.mp_perf. Writes results/mp_net.json (per configuration: summary, per-layer
table, predictions).
"""
import argparse
import json
import os


from host import run_network
from scripts.mp_pareto import OUT as PARETO, cfg_key

OUT = "results/mp_net.json"
IMPL = {"MUX": 1, "BRICK": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-arr", type=int, default=8)
    ap.add_argument("--images", type=int, default=100)
    ap.add_argument("--impl", default="BRICK", choices=list(IMPL))
    args = ap.parse_args()
    with open(PARETO) as f:
        par = json.load(f)
    cfgs = [tuple(int(c) for c in k) for k in par["rtl_points_mp4"]]
    out = {"n_arr": args.n_arr, "images": args.images, "impl": args.impl, "first_test_images": True,
           "configs": {}}
    ok_all, total, exact = True, 0, 0
    for cfg in cfgs:
        key = cfg_key(cfg)
        s = run_network.run(args.n_arr, args.images, cfg=cfg, rtl_params={"MP_IMPL": IMPL[args.impl]},
                            name=f"mp_net_{args.impl}_N{args.n_arr}_{key}")
        model = par["configs"][key]["layers_N8"] if args.n_arr == 8 else None
        layers = []
        for i, l in enumerate(s["layers"]):
            row = {k: l[k] for k in ("name", "mode", "bits", "prec", "out_prec", "M", "N", "K", "k_steps", "pairs",
                                     "A_exact", "C_exact", "out_exact", "cycles", "cycles_same_for_all_images",
                                     "mac_active", "stalls", "bytes_a", "bytes_b", "bytes_p", "bytes_c",
                                     "macs", "lane_utilisation")}
            if model:
                row["model_cycles"] = model[i]["cycles"]
            layers.append(row)
        n_ok = sum(1 for im in s["per_image"] if im["logits_match"] and all(l["bitexact"] for l in im["layers"]))
        total += args.images
        exact += n_ok
        ok_all &= s["pass"]
        out["configs"][key] = {
            "cfg": list(cfg), "pass": s["pass"], "layers_bitexact": s["layers_bitexact"],
            "inferences_bitexact": n_ok, "logits_match": s["logits_match"],
            "predictions_match": s["predictions_match"], "rtl_correct_on_sample": s["rtl_correct_on_sample"],
            "cycles_per_inference": s["per_inference"]["cycles"],
            "model_cycles_per_inference": par["configs"][key]["cycles"].get(str(args.n_arr)),
            "bytes_per_inference": sum(s["per_inference"][k] for k in ("bytes_a", "bytes_b", "bytes_p", "bytes_c")),
            "layers": layers, "predictions": [im["pred"] for im in s["per_image"]]}
        print(f"  mp-net {key}: {n_ok}/{args.images} inferences bit-exact layer by layer, "
              f"{s['predictions_match']}/{args.images} predictions = int_mp, {s['rtl_correct_on_sample']} correct; "
              f"{s['per_inference']['cycles']} cycles/inference (model "
              f"{out['configs'][key]['model_cycles_per_inference']})", flush=True)
    out.update(total_inferences=total, bitexact_inferences=exact, pass_=bool(ok_all and exact == total))
    out["pass"] = out.pop("pass_")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"mp-net: {exact}/{total} inferences bit-exact ({len(cfgs)} configurations x {args.images} images, "
          f"N_ARR={args.n_arr}, {args.impl}) -> {'PASS' if out['pass'] else 'FAIL'} -> {OUT}")
    if not out["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
