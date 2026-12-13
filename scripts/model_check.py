"""Phase 6: validate model/cycle_model.py against the RTL's PERF counters and the driver's byte
counts, for every GEMM test (results/gemm_N*.json) and every network layer
(results/net_N*.json) at N_ARR = 4, 8, 16. Cycles, MAC_ACTIVE, STALLS, bytes and bus words are
all compared (checking stalls and MACs too catches compensating errors in the cycle formula).

PPU_STAGES = 2 is a declared parameter: the first 50 N_ARR = 8 GEMM tests (same seed as
`make gemm`) are also simulated with PPU_STAGES = 2 (C must stay bit-exact) and compared with
the model at ppu_stages = 2. These runs are reported here only.

Writes results/model_check.json (mean and max relative cycle error per size, exact-match counts).
"""
import json
import sys

import numpy as np

from host.driver import MODE_RAW, run_gemms
from model.cycle_model import gemm_perf, layer_perf
from scripts.gen_gemm_tests import expected, make_test

KEYS = ("cycles", "mac_active", "stalls", "bytes_a", "bytes_b", "bytes_p", "bytes_c", "bus_words")
SIZES = (4, 8, 16)


def compare(pred, rtl):
    err = abs(pred["cycles"] - rtl["cycles"]) / rtl["cycles"]
    return err, {k: pred[k] == rtl[k] for k in KEYS if k in rtl}


def summarise(errs, exact):
    return {"count": len(errs), "mean_error": float(np.mean(errs)) if errs else None,
            "max_error": float(np.max(errs)) if errs else None,
            "exact": {k: int(sum(e[k] for e in exact)) for k in KEYS}}


def main():
    out, worst = {"sizes": {}}, 0.0
    for n in SIZES:
        with open(f"results/gemm_N{n}.json") as f:
            gemm = json.load(f)["tests"]
        errs, exact = [], []
        for t in gemm:
            p = gemm_perf(t["M"], t["N"], t["K"], n, raw=bool(t["mode"] & MODE_RAW))
            e, ex = compare(p, t)
            errs.append(e)
            exact.append(ex)
        g = summarise(errs, exact)
        with open(f"results/net_N{n}.json") as f:
            net = json.load(f)
        lerrs, lexact, layers = [], [], []
        for lay in net["layers"]:
            p = layer_perf(lay["M"], lay["N"], lay["K"], n, raw=bool(lay["mode"] & MODE_RAW))
            e, ex = compare(p, lay)
            lerrs.append(e)
            lexact.append(ex)
            layers.append({"name": lay["name"], "rtl_cycles": lay["cycles"], "model_cycles": p["cycles"],
                           "rtl_stalls": lay["stalls"], "model_stalls": p["stalls"], "error": e})
        L = summarise(lerrs, lexact)
        L["layers"] = layers
        out["sizes"][str(n)] = {"gemm": g, "net_layers": L}
        worst = max(worst, g["max_error"], L["max_error"])
        print(f"  N_ARR={n}: {g['count']} GEMMs: max cycle error {100 * g['max_error']:.3f}%, "
              f"exact cycles {g['exact']['cycles']}/{g['count']}, stalls {g['exact']['stalls']}, "
              f"MACs {g['exact']['mac_active']}, bytes_a {g['exact']['bytes_a']}, bus words "
              f"{g['exact']['bus_words']}; {L['count']} layers: max error {100 * L['max_error']:.3f}%, "
              f"exact {L['exact']['cycles']}/{L['count']}")

    # PPU_STAGES = 2 at system level (N_ARR = 8)
    rng = np.random.default_rng([1, 8])
    specs = [make_test(rng, 8, i) for i in range(50)]
    res = run_gemms(specs, 8, name="model_check_ppu2", params={"PPU_STAGES": 2})
    errs, exact, bitexact = [], [], 0
    for s, r in zip(specs, res):
        M, N, K = s.dims
        if r["ok"] and np.array_equal(r["C"], expected(s)):
            bitexact += 1
        p = gemm_perf(M, N, K, 8, raw=bool(s.mode & MODE_RAW), ppu_stages=2)
        rtl = dict(r["perf"])
        if "cycles" not in rtl:
            errs.append(1.0)
            exact.append(dict.fromkeys(KEYS, False))
            continue
        e, ex = compare(p, rtl)
        errs.append(e)
        exact.append(ex)
    p2 = summarise(errs, exact)
    p2["bitexact"] = bitexact
    out["ppu_stages_2_N8"] = p2
    worst = max(worst, p2["max_error"])
    print(f"  PPU_STAGES=2, N_ARR=8: {bitexact}/50 GEMMs bit-exact, max cycle error "
          f"{100 * p2['max_error']:.3f}%, exact cycles {p2['exact']['cycles']}/50")
    out["max_error_overall"] = worst
    out["pass"] = bool(worst <= 0.02 and bitexact == 50)
    with open("results/model_check.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"model-check: max cycle error {100 * worst:.3f}% (limit 2%, target 0) -> "
          f"{'PASS' if out['pass'] else 'FAIL'}")
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
