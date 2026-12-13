"""Stretch goal S2: double-buffered drain (EN_DBUF = 1).

Each PE gets a drain shadow register; a tile's results drain from the shadows through the PPU
while the next tile of the same N tile computes (rtl/controller.v, rtl/pe.v). This script checks,
with EN_DBUF = 1:
  - random GEMMs (the Phase 4 generator: partial tiles, RAW and ReLU modes, random bases) at
    N_ARR = 4, 8, 16: C bit-exact against int_ref, and PERF_CYCLES / MAC_ACTIVE / STALLS equal to
    model/cycle_model.gemm_perf(..., dbuf=True)
  - MNIST inference (host/run_network.py) at N_ARR = 4, 8, 16: bit-exact, per-layer cycles equal
    to the model, cycles and utilisation compared with the committed Project B runs
    (results/net_N*.json, EN_DBUF = 0).
Writes results/stretch_s2.json.
"""
import json

import numpy as np

from host.driver import MODE_RAW, run_gemms
from host.run_network import run
from model.cycle_model import gemm_perf, layer_perf
from scripts.gen_gemm_tests import expected, make_test
from scripts.fmt import fl

PARAMS = {"EN_DBUF": 1}
GEMMS = {4: 100, 8: 100, 16: 100}
IMAGES = {4: 10, 8: 20, 16: 10}
PERF = ("cycles", "mac_active", "stalls")
LKEYS = ("cycles", "mac_active", "stalls", "bytes_a", "bytes_b", "bytes_p", "bytes_c", "bus_words")


def gemm_check(n):
    rng = np.random.default_rng(2000 + n)
    specs = [make_test(rng, n, i) for i in range(GEMMS[n])]
    res = run_gemms(specs, n, name=f"s2_gemm_N{n}", params=PARAMS)
    exact = model_ok = 0
    base_cyc = dbuf_cyc = 0
    for s, r in zip(specs, res):
        M, N, K = s.dims
        raw = bool(s.mode & MODE_RAW)
        exact += bool(r["ok"] and np.array_equal(r["C"], expected(s)))
        p = gemm_perf(M, N, K, n, raw=raw, dbuf=True)
        model_ok += r["ok"] and all(r["perf"][k] == p[k] for k in PERF)
        base_cyc += gemm_perf(M, N, K, n, raw=raw)["cycles"]
        dbuf_cyc += r["perf"]["cycles"]
    out = {"count": len(specs), "bitexact": int(exact), "model_exact": int(model_ok),
           "total_cycles_base_model": int(base_cyc), "total_cycles_dbuf_rtl": int(dbuf_cyc)}
    print(f"  N_ARR={n}: {exact}/{len(specs)} random GEMMs bit-exact, {model_ok} cycle-model exact; "
          f"cycles {base_cyc} -> {dbuf_cyc}")
    return out


def net_check(n):
    s = run(n, IMAGES[n], name=f"s2_net_N{n}", rtl_params=PARAMS)
    with open(f"results/net_N{n}.json") as f:
        base = json.load(f)
    layers, model_ok = [], True
    for lay, b in zip(s["layers"], base["layers"]):
        p = layer_perf(lay["M"], lay["N"], lay["K"], n, raw=bool(lay["mode"] & MODE_RAW), dbuf=True)
        ex = all(p[k] == lay[k] for k in LKEYS)
        model_ok &= ex
        layers.append({"name": lay["name"], "cycles_base": b["cycles"], "cycles_dbuf": lay["cycles"],
                       "utilisation_base": b["utilisation"], "utilisation_dbuf": lay["utilisation"],
                       "model_exact": ex})
    pb, pd = base["per_inference"], s["per_inference"]
    out = {"images": IMAGES[n], "bitexact": bool(s["pass"]), "logits_match": s["logits_match"],
           "model_exact": bool(model_ok), "layers": layers,
           "cycles_base": pb["cycles"], "cycles_dbuf": pd["cycles"],
           "utilisation_base": pb["utilisation"], "utilisation_dbuf": pd["utilisation"],
           "speedup": pb["cycles"] / pd["cycles"]}
    print(f"  N_ARR={n} MNIST: {s['logits_match']}/{IMAGES[n]} bit-exact, model "
          f"{'exact' if model_ok else 'NOT exact'}; cycles/inference {pb['cycles']} -> {pd['cycles']}, "
          f"utilisation {fl(100 * pb['utilisation'], 1)}% -> {fl(100 * pd['utilisation'], 1)}%")
    return out


def main():
    sizes = {}
    for n in (4, 8, 16):
        sizes[str(n)] = {"gemm": gemm_check(n), "mnist": net_check(n)}
    ok = all(v["gemm"]["bitexact"] == v["gemm"]["count"] == v["gemm"]["model_exact"]
             and v["mnist"]["bitexact"] and v["mnist"]["model_exact"] for v in sizes.values())
    m8 = sizes["8"]["mnist"]
    res = {
        "id": "S2", "name": "Double buffering (drain overlaps the next tile)",
        "status": "done" if ok else "failed", "pass": bool(ok), "params": PARAMS, "sizes": sizes,
        "cost": "one 32-bit shadow register per PE plus a drain counter (see results/synth_logs for "
                "Project B's default build; S2 is not synthesised)",
        "latency_note": "accelerator cycles only; host im2col/pooling and bus transfers not included",
        "summary": (f"MNIST N_ARR=8: {m8['cycles_base']} -> {m8['cycles_dbuf']} cycles/inference "
                    f"({fl(m8['speedup'], 3)}x), utilisation {fl(100 * m8['utilisation_base'], 1)}% -> "
                    f"{fl(100 * m8['utilisation_dbuf'], 1)}%; bit-exact and cycle model exact at N_ARR = 4, 8, 16"),
    }
    with open("results/stretch_s2.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"stretch S2: {'PASS' if ok else 'FAIL'} -> results/stretch_s2.json")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
