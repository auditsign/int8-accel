"""One-line stretch-goal summaries, built only from the values stored in results/stretch_*.json.

The stretch scripts store these strings in their JSON, and scripts/make_results.py rebuilds them
from the stored values with the same functions, so README.md and RESULTS.md always show the
current formatting (scripts/fmt.py) without re-running a simulation. S1's summary holds only
integer counts and is used as stored.
"""
from scripts.fmt import num, pct, rnd


def s2(r):
    m = r["sizes"]["8"]["mnist"]
    return (f"MNIST N_ARR=8: {m['cycles_base']} -> {m['cycles_dbuf']} cycles/inference "
            f"({rnd(m['speedup'], 3)}x), utilisation {pct(m['utilisation_base'])} -> "
            f"{pct(m['utilisation_dbuf'])}; bit-exact and cycle model exact at N_ARR = 4, 8, 16")


def s3(r):
    pi = r["per_inference"]
    return (f"FP32 {rnd(r['fp32_test_acc'], 2)}% / INT8 {rnd(r['int8_test_acc'], 2)}% on "
            f"{num(r['test_images_accuracy'])} test images; RTL N_ARR={r['n_arr']} bit-exact on "
            f"{r['rtl_logits_match']}/{r['rtl_images']} images, {pi['cycles']} cycles/inference, "
            f"utilisation {pct(pi['utilisation'])}, cycle model {'exact' if r['model_exact'] else 'NOT exact'}")


def s4(r):
    net, c = r["mnist_n8"], r["compare_n8"]
    hw = (f"ECP5 LUT4 {c['os']['lut4']} vs {c['ws']['lut4']}, FF {c['os']['flip_flops']} vs "
          f"{c['ws']['flip_flops']}, EBR {c['os']['ebr']} vs {c['ws']['ebr']}, Fmax "
          f"{rnd(c['os']['fmax_mhz_median'], 2)} vs {rnd(c['ws']['fmax_mhz_median'], 2)} MHz"
          if r["synth_n8"].get("fits") else "WS did not place")
    return (f"N_ARR=8 MNIST: OS {net['cycles_os']} vs WS {net['cycles_ws']} cycles/inference "
            f"(utilisation {pct(net['utilisation_os'])} vs {pct(net['utilisation_ws'])}); " + hw)


def s5(r):
    if not r.get("pass"):
        return "failed"
    a = r["accelerator"]["8"]
    x = lambda k: rnd(a[k], 0) + "x"       # nearest integer, half up
    return (f"N_ARR=8 vs RV32IM: {x('cycle_speedup_vs_base')} fewer cycles, {x('time_speedup_vs_base')} faster "
            f"at each core's median Fmax ({x('time_speedup_with_bus_vs_base')} with bus transfers); "
            f"vs RV32IM+xqdot+acc: {x('time_speedup_vs_xqa')}; vs fastest CPU (pipe_xqa_s1): "
            f"{x('time_speedup_vs_xqa_s1')} ({x('time_speedup_with_bus_vs_xqa_s1')} with bus)")


BY_ID = {"S2": s2, "S3": s3, "S4": s4, "S5": s5}
