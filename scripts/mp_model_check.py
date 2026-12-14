"""Project 1 cycle-model check (MIXPREC_PLAN.md MP5, objective MP-O5).

Recomputes model/cycle_model.mp_perf for every MP random GEMM run on the RTL
(results/mp_gemm_tests.json: 18 sets x 3 modes x 200 tests) and for every layer of every
configuration of the MP4 network runs (results/mp_net.json), and compares cycles, MAC_ACTIVE and
stalls with the RTL's PERF counters. Acceptance: maximum cycle error within 2% (the target is 0).
Writes results/mp_model_check.json.
"""
import json

from host.driver import MODE_RAW
from model.cycle_model import mp_perf

TESTS = "results/mp_gemm_tests.json"
NET = "results/mp_net.json"
OUT = "results/mp_model_check.json"
BITS = {0: 8, 1: 4, 2: 2, 3: 8}        # PREC -> lane width; PREC 11 runs with P8 timing
LIMIT_PCT = 2.0


def err_pct(rtl, model):
    return 100.0 * abs(rtl - model) / model


def main():
    with open(TESTS) as f:
        tables = json.load(f)
    sets, worst, n_gemm, exact_gemm = {}, 0.0, 0, 0
    for key, tab in sorted(tables.items()):
        fi = {k: i for i, k in enumerate(tab["fields"])}
        n_arr = int(key.split("_N")[1])
        for mode_key in ("P8", "P4", "P2"):
            e_max, n_exact = 0.0, 0
            for row in tab[mode_key]:
                M, N, K = row[fi["M"]], row[fi["N"]], row[fi["K"]]
                p = mp_perf(M, N, K, n_arr, bits=BITS[row[fi["prec"]]], raw=bool(row[fi["mode"]] & MODE_RAW))
                e = err_pct(row[fi["cycles"]], p["cycles"])
                e_max = max(e_max, e)
                n_exact += (row[fi["cycles"]] == p["cycles"] and row[fi["mac_active"]] == p["mac_active"]
                            and row[fi["stalls"]] == p["stalls"])
            sets[f"{key}_{mode_key}"] = {"gemms": len(tab[mode_key]), "exact": n_exact, "max_cycle_error_pct": e_max}
            worst = max(worst, e_max)
            n_gemm += len(tab[mode_key])
            exact_gemm += n_exact
    with open(NET) as f:
        net = json.load(f)
    layers, n_lay, exact_lay = {}, 0, 0
    for key, c in net["configs"].items():
        for l in c["layers"]:
            p = mp_perf(l["M"], l["N"], l["K"], net["n_arr"], bits=l["bits"], raw=bool(l["mode"] & MODE_RAW))
            e = err_pct(l["cycles"], p["cycles"])
            ex = l["cycles"] == p["cycles"] and l["mac_active"] == p["mac_active"] and l["stalls"] == p["stalls"]
            layers[f"{key}_{l['name']}"] = {"rtl_cycles": l["cycles"], "model_cycles": p["cycles"],
                                            "error_pct": e, "exact": bool(ex)}
            worst = max(worst, e)
            n_lay += 1
            exact_lay += ex
    res = {"limit_pct": LIMIT_PCT, "max_cycle_error_pct": worst,
           "gemms": n_gemm, "gemms_exact": exact_gemm, "net_layers": n_lay, "net_layers_exact": exact_lay,
           "pass": worst <= LIMIT_PCT, "gemm_sets": sets, "net_layers_detail": layers,
           "note": "exact = cycles, MAC_ACTIVE and stalls all equal; network layers from results/mp_net.json "
                   f"(N_ARR = {net['n_arr']}, {net['impl']})"}
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print(f"mp-model-check: {exact_gemm}/{n_gemm} random GEMMs and {exact_lay}/{n_lay} network layers exact "
          f"(cycles, MAC_ACTIVE, stalls); max cycle error {worst:.3f}% (limit {LIMIT_PCT}%) -> "
          f"{'PASS' if res['pass'] else 'FAIL'} -> {OUT}")
    if not res["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
