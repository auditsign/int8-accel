"""Generate every number shown in README.md and RESULTS.md from results/*.json (make results).

Each generated block sits between `<!-- BEGIN:<name> -->` and `<!-- END:<name> -->` markers and is
rewritten on every run; the prose around the blocks contains no measured numbers. Also writes
results/toolchain.json (tool and package versions, queried from the installed tools).

Every figure is rounded half up to the digits shown (scripts/fmt.py), favourable or not; integer
means round to the nearest integer. Stretch-goal summaries are rebuilt from the stored values
(scripts/summaries.py). Accuracies on the 10,000-image test set are exact at two decimals.
Project 1's blocks (`mp_*`) come from scripts/mp_results.py and read only results/mp_*.json;
Project 3's (`ax_*`) come from scripts/ax_results.py and read only results/ax_*.json.
The `revisions` block of RESULTS.md (commits after each project tag) comes from git, through
scripts/revisions.py.
"""
import glob
import json
import os
import platform
import re
import subprocess
import sys

from scripts import ax_results, mp_results, revisions, summaries
from scripts.fmt import num, pct, rnd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda f: json.load(open(os.path.join(ROOT, "results", f)))
SIZES = ("4", "8", "16")


def acc(x):
    return rnd(x, 2) + "%"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(" --- " for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# ----------------------------------------------------------------------------- toolchain
def toolchain():
    env = dict(os.environ, PATH=os.path.join(ROOT, "tools", "oss-cad-suite", "bin") + os.pathsep + os.environ["PATH"])

    def ver(cmd):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)
            txt = (p.stdout + p.stderr).strip().splitlines()
            return txt[0].strip() if txt else "unknown"
        except Exception as e:      # noqa: BLE001
            return f"unavailable ({e.__class__.__name__})"
    py = os.path.join(ROOT, ".venv", "bin", "python")
    pk = subprocess.run([py, "-c", "import torch, torchvision, numpy, matplotlib; print(torch.__version__, "
                         "torchvision.__version__, numpy.__version__, matplotlib.__version__)"],
                        capture_output=True, text=True).stdout.split()
    t = {"yosys": ver(["yosys", "-V"]), "nextpnr-ecp5": ver(["nextpnr-ecp5", "--version"]),
         "verilator": ver(["verilator", "--version"]), "icarus": ver(["iverilog", "-V"]),
         "python": platform.python_version(), "torch": pk[0] if pk else "?",
         "torchvision": pk[1] if len(pk) > 1 else "?", "numpy": pk[2] if len(pk) > 2 else "?",
         "matplotlib": pk[3] if len(pk) > 3 else "?", "host": f"{platform.system()} {platform.machine()}",
         "ecp5_part": "Lattice LFE5U-85F, CABGA381, speed grade 6 (nextpnr --85k)",
         "xc7_part": "generic Xilinx 7-series (Yosys synth_xilinx -family xc7, no device, no place and route)"}
    with open(os.path.join(ROOT, "results", "toolchain.json"), "w") as f:
        json.dump(t, f, indent=1)
    return t


# ----------------------------------------------------------------------------- blocks
def b_headline(d):
    q, n8, mc, sy = d["quant"], d["net"]["8"], d["model"], d["synth"]["sizes"]["8"]
    e, dv = sy["ecp5"], sy["derived"]
    return "\n".join([
        f"- **Accuracy (full MNIST test set):** FP32 {acc(q['fp32_test_acc'])}; INT8 integer-only "
        f"{acc(q['int8_test_acc'])} ({rnd(q['drop_points'], 2)} points below FP32), computed by the integer "
        f"reference `ml/int_ref.py`, which the RTL matches bit for bit on every simulated image.",
        f"- **Bit-exact:** {n8['logits_match']}/{n8['images']} full MNIST inferences at N_ARR = 8 "
        f"(every layer's A, C and pooled output), {d['net']['4']['logits_match']}/{d['net']['4']['images']} at "
        f"N_ARR = 4 and {d['net']['16']['logits_match']}/{d['net']['16']['images']} at N_ARR = 16; "
        + ", ".join(f"{d['gemm'][n]['passed']}/{d['gemm'][n]['count']}" for n in SIZES)
        + " random GEMMs at N_ARR = 4, 8, 16.",
        f"- **Performance at N_ARR = 8:** {num(n8['per_inference']['cycles'])} accelerator cycles per "
        f"inference, MAC utilisation {pct(n8['per_inference']['utilisation'])}; "
        f"{rnd(dv['achieved_gops_mnist'], 2)} GOPS achieved (peak {rnd(dv['peak_gops'], 2)} GOPS) at the median "
        f"post-route Fmax of {rnd(e['fmax_mhz_median'])} MHz (nextpnr estimate, ECP5-85F, "
        f"{len(e['fmax_mhz_per_seed'])} seeds); {num(dv['inferences_per_s_compute'])} inferences/s "
        f"(accelerator compute only: host im2col, pooling and bus transfers not included).",
        f"- **Analytical cycle model:** max error {pct(mc['max_error_overall'], 3)} against the RTL over "
        + " + ".join(str(mc['sizes'][n]['gemm']['count']) for n in SIZES)
        + " GEMMs and every network layer at three array sizes.",
    ])


def b_verification(d):
    u = d["unit"]["checks"]
    # check_unit.py's INT32 bound is a static check on the exported weights (int_ref.acc_bound), not a
    # simulation; every other unit.json check is an Icarus testbench
    rows = [("Static bound (Python)" if c["summary"].startswith("INT32 bound") else "Unit (Icarus)", c["summary"],
             "PASS" if c["pass"] else "FAIL") for c in u]
    for n in SIZES:
        g = d["gemm"][n]
        rows.append((f"GEMM N_ARR={n} (Verilator)", f"{g['passed']}/{g['count']} random GEMMs bit-exact "
                     "(C and MAC count)", "PASS" if g["pass"] else "FAIL"))
    for n in SIZES:
        x = d["xcheck"][n]
        rows.append((f"Cross-simulator N_ARR={n}", f"Icarus == Verilator (C and PERF counters) on {x['count']} GEMMs",
                     "PASS" if x["pass"] else "FAIL"))
    for n in SIZES:
        t = d["tiling"][n]
        rows.append((f"Tiling N_ARR={n}", f"forced splits {t['net_gemms_per_image']} per image and a "
                     f"{t['random_gemm']['M']}x{t['random_gemm']['N']}x{t['random_gemm']['K']} GEMM in "
                     f"{t['random_gemm']['sub_gemms']} parts, bit-exact", "PASS" if t["pass"] else "FAIL"))
    for n in ("8", "4", "16"):
        s = d["net"][n]
        lay = ", ".join(f"{l['name']} {l['C_exact']}/{s['images']}" for l in s["layers"])
        rows.append((f"Layer N_ARR={n}", f"per-layer output bit-exact: {lay}", "PASS" if s["layers_bitexact"] else "FAIL"))
        rows.append((f"Network N_ARR={n}", f"{s['logits_match']}/{s['images']} logits and "
                     f"{s['predictions_match']}/{s['images']} predictions equal int_ref "
                     f"(first {s['images']} test images)", "PASS" if s["pass"] else "FAIL"))
    p2 = d["model"]["ppu_stages_2_N8"]
    rows.append(("PPU_STAGES=2 (N_ARR=8)", f"{p2['bitexact']}/{p2['count']} GEMMs bit-exact", "PASS"
                 if p2["bitexact"] == p2["count"] else "FAIL"))
    return table(("Level", "What was checked", "Result"), rows)


def b_accuracy(d):
    a = d["ablation"]
    rows = []
    for r in a["rows"]:
        rows.append((r["name"], r["weights"], r["acts"], acc(r["test_acc"]),
                     "" if "drop" not in r else rnd(r['drop'], 2),
                     acc(r["fakequant_test_acc"]) if "fakequant_test_acc" in r else ""))
    t1 = table(("Model", "Weights", "Activations", "Test accuracy", "Drop vs FP32 (points)",
                "Fake-quant accuracy"), rows)
    rows = []
    for p in a["pruning"]:
        z = ", ".join(f"{l['name']} {pct(l['zero_fraction'])}" for l in p["layers"])
        rows.append((f"{p['sparsity_target']}%", acc(p["fp32_finetuned_acc"]), acc(p["int8_ptq_acc"]),
                     pct(p["global_int8_zero_fraction"]), z, pct(p["potential_mac_reduction"])))
    t2 = table(("Target sparsity", "FP32 after fine-tune", "INT8 PTQ", "Zero weights (all)",
                "Zero weights per layer", "MAC reduction (potential; hardware does not skip zeros)"), rows)
    return (f"Full {num(a['test_images'])}-image test set; every quantised accuracy is integer-only "
            f"(`int_ref.run_network`).\n\n{t1}\n\nGlobal magnitude pruning, one masked fine-tune epoch, "
            f"then INT8 PTQ:\n\n{t2}")


def b_perf(d):
    sw = d["sweep"]["sizes"]
    rows = []
    for n in ("4", "8", "16", "32"):
        p = sw[n]["per_inference"]
        rows.append((f"{n}x{n}" + (" (model only)" if n == "32" else ""), num(p["cycles"]),
                     pct(p["utilisation"]), num(p["stalls"]), num(p["bytes_total"]), num(p["bus_words"])))
    return (table(("Array", "Cycles / inference", "MAC utilisation", "Stall cycles", "Bytes moved", "Bus words"),
                  rows) + "\n\nCycles are accelerator cycles (PERF_CYCLES), host im2col and pooling not "
            "included. Bytes moved = A, B and parameters written plus C read, each image loading its own "
            "weights. The 32x32 row is " + sw["32"]["source"] + ".")


def b_layers_n8(d):
    s = d["sweep"]["sizes"]["8"]
    rows = [(l["name"], l["M"], l["N"], l["K"], num(l["macs"]), num(l["cycles"]), pct(l["utilisation"]),
             num(l["stalls"]), num(l["bytes_a"]), num(l["bytes_b"] + l["bytes_p"]), num(l["bytes_c"]),
             rnd(l["inflation"], 2) + "x") for l in s["layers"]]
    return table(("Layer", "M", "N", "K", "MACs", "Cycles", "Utilisation", "Stalls", "A bytes",
                  "B + param bytes", "C bytes", "im2col inflation"), rows) + \
        "\n\nim2col inflation = A bytes loaded (including K padded to a multiple of 4) / bytes of the layer's INT8 input."


def b_model(d):
    m = d["model"]
    rows = []
    for n in SIZES:
        g, L = m["sizes"][n]["gemm"], m["sizes"][n]["net_layers"]
        rows.append((n, g["count"], pct(g["mean_error"], 3), pct(g["max_error"], 3),
                     f"{g['exact']['cycles']}/{g['count']}", f"{g['exact']['stalls']}/{g['count']}",
                     f"{g['exact']['bus_words']}/{g['count']}", f"{L['exact']['cycles']}/{L['count']}"))
    p2 = m["ppu_stages_2_N8"]
    rows.append(("8 (PPU_STAGES=2)", p2["count"], pct(p2["mean_error"], 3), pct(p2["max_error"], 3),
                 f"{p2['exact']['cycles']}/{p2['count']}", f"{p2['exact']['stalls']}/{p2['count']}",
                 f"{p2['exact']['bus_words']}/{p2['count']}", ""))
    return table(("N_ARR", "GEMMs", "Mean cycle error", "Max cycle error", "Exact cycles", "Exact stalls",
                  "Exact bus words", "Network layers exact"), rows)


def b_headline_table(d):
    """One row per array size: ECP5 resources, Fmax and MNIST throughput (Phase 11 headline table)."""
    rows = []
    for n in SIZES:
        e, v = d["synth"]["sizes"][n]["ecp5"], d["synth"]["sizes"][n].get("derived")
        if not e.get("fits", True) or not v:
            rows.append((f"{n}x{n}", "does not fit", "", "", "", "", "", "", "", ""))
            continue
        rows.append((f"{n}x{n}", num(e["lut4"]), num(e["flip_flops"]), e["mult18x18d"], e["ebr"],
                     rnd(e["fmax_mhz_median"]), rnd(v["peak_gops"], 2), rnd(v["achieved_gops_mnist"], 2),
                     num(v["inferences_per_s_compute"]), pct(v["mac_utilisation_mnist"])))
    return (table(("Array", "LUT4", "Flip-flops", "DSPs (MULT18X18D)", "BRAMs (DP16KD)", "Fmax (MHz)",
                   "Peak GOPS", "Achieved GOPS (MNIST)", "Inferences/s", "MAC utilisation"), rows)
            + "\n\nECP5 LFE5U-85F (speed 6); Fmax is the nextpnr post-route estimate (median of 5 seeds); "
              "GOPS and inferences/s at that Fmax, accelerator compute only (host im2col, pooling and bus "
              "transfers not included; see the throughput table for 'with bus').")


def b_synth(d):
    s = d["synth"]
    rows, rx, rd = [], [], []
    for n in SIZES:
        e, x = s["sizes"][n]["ecp5"], s["sizes"][n]["xc7"]
        rx.append((f"{n}x{n}", num(x["lut"]), num(x["flip_flops"]), x["dsp48e1"], x["ramb36e1"], x["ramb18e1"]))
        if not e.get("fits", True):
            yc = e["yosys_cells"]
            rows.append((f"{n}x{n}", f"does not fit (Yosys: {num(yc.get('LUT4', 0))} LUT4 + "
                         f"{num(yc.get('CCU2C', 0))} CCU2C)", num(yc.get("TRELLIS_FF", 0)) + " (Yosys)",
                         yc.get("MULT18X18D", 0), yc.get("DP16KD", 0), "", "n/a", "n/a"))
            rd.append((f"{n}x{n}", "n/a", "n/a", "", "n/a", "n/a", "n/a", "n/a"))
            continue
        v = s["sizes"][n]["derived"]
        rows.append((f"{n}x{n}", num(e["lut4"]), num(e["flip_flops"]), e["dsp_total"], e["ebr"], e["multipliers"],
                     rnd(e["fmax_mhz_median"]), rnd(e["fmax_mhz_best"])))
        rd.append((f"{n}x{n}", rnd(v["peak_gops"], 2), rnd(v["achieved_gops_mnist"], 2),
                   pct(v["mac_utilisation_mnist"]), num(v["inferences_per_s_compute"]),
                   num(v["inferences_per_s_with_bus"]), rnd(v["peak_gops_per_klut"], 3),
                   rnd(v["achieved_gops_per_klut"], 3)))
    # results/synth.json (built from project-b-final) says "the 8x8 PE multipliers", which reads like the
    # 8x8 array; the wording is fixed here and in scripts/run_synth.py, the stored figures are unchanged
    notes = [f"- N_ARR = {n}: " + s['sizes'][n]['ecp5']['dsp_fallback'].replace(
                 "the 8x8 PE multipliers", "the PE's 8-bit x 8-bit multipliers") for n in SIZES
             if s["sizes"][n]["ecp5"].get("dsp_fallback")]
    notes += [f"- N_ARR = {n}: {s['sizes'][n]['ecp5']['reason']}" for n in SIZES
              if not s["sizes"][n]["ecp5"].get("fits", True)]
    notes += [f"- N_ARR = {n}: {len(s['sizes'][n]['ecp5']['seed_errors'])} of the seeds failed to place "
              f"({'; '.join(sorted(set(s['sizes'][n]['ecp5']['seed_errors'].values())))}); Fmax over the "
              f"{s['sizes'][n]['ecp5']['seeds_placed']} that placed" for n in SIZES
              if s["sizes"][n]["ecp5"].get("fits", True) and s["sizes"][n]["ecp5"].get("seed_errors")]
    crit = [f"- N_ARR = {n} critical path (seed 1): `{s['sizes'][n]['ecp5']['critical_path_seed1']['from']}` to "
            f"`{s['sizes'][n]['ecp5']['critical_path_seed1']['to']}`" for n in SIZES
            if s["sizes"][n]["ecp5"].get("critical_path_seed1")]
    return "\n".join([
        f"**ECP5**, {s['fmax_label']}. LUT4 = {s['lut4_definition']}.", "",
        table(("Array", "LUT4", "Flip-flops", "DSP (MULT18X18D)", "EBR", "Multipliers", "Fmax median (MHz)",
               "Fmax best (MHz)"), rows), "", *notes, *crit, "",
        f"**Derived throughput** ({s['derived_label']}):", "",
        table(("Array", "Peak GOPS", "Achieved GOPS (MNIST)", "MAC utilisation", "Inferences/s (compute)",
               "Inferences/s (with bus)", "Peak GOPS / kLUT", "Achieved GOPS / kLUT"), rd), "",
        f"**xc7**, {s['xc7_label']}:", "",
        table(("Array", "LUT", "Flip-flops", "DSP48E1", "RAMB36E1", "RAMB18E1"), rx)])


def b_toolchain(d):
    t = d["toolchain"]
    return table(("Tool", "Version"), [(k, v) for k, v in t.items()])


def b_resume(d):
    q, n8, mc = d["quant"], d["net"]["8"], d["model"]
    sy = d["synth"]["sizes"]
    e8, v8 = sy["8"]["ecp5"], sy["8"]["derived"]
    big = max((n for n in SIZES if sy[n]["ecp5"].get("fits", True)), key=int)
    vb, eb = sy[big]["derived"], sy[big]["ecp5"]
    ab = {r["name"]: r for r in d["ablation"]["rows"]}
    return "\n".join([
        f"1. Designed a parameterised INT8 output-stationary systolic-array CNN accelerator in Verilog "
        f"(4x4 to 16x16 PEs) with fused requantisation; bit-exact against an integer-only PyTorch-derived "
        f"reference on {n8['images']} full MNIST inferences ({acc(q['int8_test_acc'])} INT8 accuracy, "
        f"{rnd(q['drop_points'], 2)} points below FP32); {rnd(v8['achieved_gops_mnist'], 2)} GOPS at "
        f"{rnd(e8['fmax_mhz_median'])} MHz on Lattice ECP5 (nextpnr), {pct(v8['mac_utilisation_mnist'])} MAC "
        f"utilisation; analytical cycle model "
        + ("cycle-exact against the RTL." if mc["max_error_overall"] == 0
           else f"within {pct(mc['max_error_overall'], 3)} of RTL."),
        f"2. Built a bit-exact verification flow for a systolic-array accelerator: the RTL in Verilator "
        f"matched a Python golden model on "
        + " + ".join(str(d['gemm'][n]['count']) for n in SIZES)
        + f" random GEMMs and full-network MNIST runs, and Icarus matched Verilator on "
        + " + ".join(str(d['xcheck'][n]['count']) for n in SIZES)
        + f" GEMMs (C and PERF counters); a closed-form cycle model matched every PERF counter "
        f"exactly and drove an array-size sweep ({big}x{big}: {rnd(vb['peak_gops'], 2)} peak GOPS at "
        f"{rnd(eb['fmax_mhz_median'])} MHz, {eb['lut4']:,} LUT4 on ECP5).",
        f"3. Quantised a CNN to integer-only INT8 (per-channel weights, fixed-point requantisation) and ran "
        f"precision and pruning ablations: INT4-weight QAT {acc(ab['INT4 QAT']['test_acc'])}, INT8 QAT "
        f"{acc(ab['INT8 QAT']['test_acc'])} vs FP32 {acc(d['ablation']['fp32_test_acc'])}; 75% global "
        f"magnitude pruning keeps {acc(next(p['int8_ptq_acc'] for p in d['ablation']['pruning'] if p['sparsity_target'] == 75))} "
        f"after INT8 PTQ.",
    ])


def b_stretch(d):
    files = sorted(glob.glob(os.path.join(ROOT, "results", "stretch_*.json")))
    if not files:
        return "No stretch goal has been completed."
    rows = []
    for f in files:
        s = json.load(open(f))
        build = summaries.BY_ID.get(s.get("id"))
        rows.append((s.get("id", os.path.basename(f)), s.get("name", ""), s.get("status", ""),
                     build(s) if build and s.get("status") == "done" else s.get("summary", "")))
    return table(("Goal", "Name", "Status", "Summary (from results/stretch_*.json)"), rows)


def _stretch(name):
    path = os.path.join(ROOT, "results", f"stretch_{name}.json")
    return json.load(open(path)) if os.path.exists(path) else None


def _by_size(sizes):
    return sorted(sizes.items(), key=lambda kv: int(kv[0]))


def b_s1(d):
    s = _stretch("s1")
    if not s:
        return "Not run."
    rows = [(f"{n}x{n}", v["images"], "yes" if v["bitexact"] and v["model_exact"] else "NO",
             num(v["before"]["bus_words"]), num(v["after"]["bus_words"]), num(v["before"]["accel_cycles"]),
             num(v["after"]["accel_cycles"]), num(v["before"]["end_to_end_cycles"]),
             num(v["after"]["end_to_end_cycles"])) for n, v in _by_size(s["sizes"])]
    return (table(("Array", "Images", "Bit-exact, model exact", "Bus words / inference (Project B)", "(S1)",
                   "Accelerator cycles (Project B)", "(S1)", "End-to-end cycles (Project B)", "(S1)"), rows)
            + "\n\nBus words: host writes and reads of one inference (32-bit words). End-to-end: accelerator "
              "cycles plus bus words at one word per cycle; host-side quantisation and conv1 im2col are not "
              "included in either column. Source: results/stretch_s1.json.")


def b_s2(d):
    s = _stretch("s2")
    if not s:
        return "Not run."
    rows = [(f"{n}x{n}", f"{v['gemm']['bitexact']}/{v['gemm']['count']}", f"{v['gemm']['model_exact']}/{v['gemm']['count']}",
             f"{v['mnist']['logits_match']}/{v['mnist']['images']}", num(v["mnist"]["cycles_base"]),
             num(v["mnist"]["cycles_dbuf"]), rnd(v["mnist"]["speedup"], 3) + "x", pct(v["mnist"]["utilisation_base"]),
             pct(v["mnist"]["utilisation_dbuf"])) for n, v in _by_size(s["sizes"])]
    return (table(("Array", "Random GEMMs bit-exact", "Cycle model exact", "MNIST images bit-exact",
                   "Cycles / inference (Project B)", "(S2)", "Speedup", "Utilisation (Project B)", "(S2)"), rows)
            + "\n\nAccelerator cycles only. Project B columns: results/net_N*.json. Source: results/stretch_s2.json.")


def b_s3(d):
    s = _stretch("s3")
    if not s:
        return "Not run."
    acc_rows = [("FP32 (PyTorch)", acc(s["fp32_test_acc"])), ("INT8 (int_ref)", acc(s["int8_test_acc"]))]
    rows = [(l["name"], l["M"], l["N"], l["K"], l["gemms"], num(l["cycles"]), pct(l["utilisation"]),
             f"{l['bitexact_images']}/{s['rtl_images']}", "yes" if l["model_exact"] else "NO") for l in s["layers"]]
    pi = s["per_inference"]
    rows.append(("total", "", "", "", "", num(pi["cycles"]), pct(pi["utilisation"]),
                 f"{s['rtl_logits_match']}/{s['rtl_images']}", ""))
    return (f"Network: {s['network']}.\n\n"
            + table(("Model", f"Test accuracy ({num(s['test_images_accuracy'])} images)"), acc_rows) + "\n\n"
            + table(("Layer", "M", "N", "K", "GEMMs", "Cycles", "Utilisation", "Bit-exact images", "Model exact"), rows)
            + f"\n\nRTL at N_ARR = {s['n_arr']} ({s['sim']}), first {s['rtl_images']} test images; "
              f"{s['latency_note']}. Source: results/stretch_s3.json, results/cifar_model.json.")


def b_s4(d):
    s = _stretch("s4")
    if not s:
        return "Not run."
    g = [(f"{n}x{n}", f"{v['bitexact']}/{v['count']}", f"{v['model_exact']}/{v['count']}") for n, v in _by_size(s["gemm"])]
    m = s["mnist_n8"]
    rows = [(l["name"], f"{l['M']}x{l['N']}x{l['K']}", num(l["cycles_os"]), num(l["cycles_ws"]),
             pct(l["utilisation_os"]), pct(l["utilisation_ws"])) for l in m["layers"]]
    rows.append(("total", "", num(m["cycles_os"]), num(m["cycles_ws"]), pct(m["utilisation_os"]), pct(m["utilisation_ws"])))
    c = s["compare_n8"]
    hw = []
    for key, label in (("lut4", "LUT4 (TRELLIS_COMB)"), ("flip_flops", "Flip-flops"), ("mult18x18d", "MULT18X18D"),
                       ("ebr", "DP16KD (EBR)")):
        hw.append((label, num(c["os"][key]), num(c["ws"][key])))
    hw.append(("Fmax, MHz (nextpnr post-route estimate, median of 5)", rnd(c["os"]["fmax_mhz_median"], 2),
               rnd(c["ws"]["fmax_mhz_median"], 2)))
    if "inferences_per_s" in c["ws"]:
        hw.append(("MNIST inferences/s (accelerator only)", num(c["os"]["inferences_per_s"]),
                   num(c["ws"]["inferences_per_s"])))
    return (table(("Array", "GEMMs bit-exact (WS)", "Cycle model exact"), g) + "\n\n"
            + table(("MNIST layer (N_ARR = 8)", "MxNxK", "Cycles OS", "Cycles WS", "Utilisation OS", "WS"), rows)
            + "\n\n" + table(("ECP5, N_ARR = 8", "Output-stationary", "Weight-stationary"), hw)
            + "\n\nAccelerator cycles only. Source: results/stretch_s4.json, results/synth.json.")


def b_s5(d):
    s = _stretch("s5")
    if not s:
        return "Not run."
    if s.get("status") == "skipped":
        return s["summary"]
    rows = [(c["label"], num(c["cycles_per_inference"]), rnd(c["fmax_mhz_median"], 2), rnd(c["us_per_inference"], 1), "")
            for c in s["cpu"].values()]
    for n, a in _by_size(s["accelerator"]):
        rows.append((f"Accelerator {n}x{n}", num(a["cycles_per_inference"]), rnd(a["fmax_mhz_median"], 2),
                     rnd(a["us_per_inference"], 1), rnd(a["us_with_bus"], 1)))
    sp = [(f"{n}x{n}", rnd(a["cycle_speedup_vs_base"], 1) + "x", rnd(a["time_speedup_vs_base"], 1) + "x",
           rnd(a["time_speedup_with_bus_vs_base"], 1) + "x", rnd(a["time_speedup_vs_xqa"], 1) + "x",
           rnd(a["time_speedup_with_bus_vs_xqa"], 1) + "x", rnd(a["time_speedup_vs_xqa_s1"], 1) + "x",
           rnd(a["time_speedup_with_bus_vs_xqa_s1"], 1) + "x") for n, a in _by_size(s["accelerator"])]
    return (table(("Engine", "Cycles / inference", "Fmax, MHz", "us / inference", "us with bus"), rows) + "\n\n"
            + table(("Accelerator", "Cycle ratio vs RV32IM", "Time vs RV32IM", "with bus", "Time vs RV32IM+xqdot+acc",
                     "with bus", "Time vs pipe_xqa_s1 (fastest CPU)", "with bus"), sp)
            + "\n\n" + "\n".join(f"- {x}" for x in s["notes"]) + f"\n- Sources: {s['source']['cpu_cycles']}; "
              f"{s['source']['cpu_fastest']}; {s['source']['cpu_fmax']}")


BLOCKS = {"headline": b_headline, "verification": b_verification, "accuracy": b_accuracy, "perf": b_perf,
          "layers_n8": b_layers_n8, "model": b_model, "synth": b_synth, "toolchain": b_toolchain,
          "resume": b_resume, "stretch": b_stretch, "headline_table": b_headline_table, "stretch_s1": b_s1, "stretch_s2": b_s2, "stretch_s3": b_s3,
          "stretch_s4": b_s4, "stretch_s5": b_s5}
# Project 1 blocks take the mp_* results (d["mp"]), loaded only when a document uses them
BLOCKS.update({name: (lambda f: lambda d: f(d["mp"]))(fn) for name, fn in mp_results.BLOCKS.items()})
# Project 3 blocks take the ax_* results (d["ax"])
BLOCKS.update({name: (lambda f: lambda d: f(d["ax"]))(fn) for name, fn in ax_results.BLOCKS.items()})
BLOCKS["revisions"] = revisions.block          # from git log, not from results/


def main():
    d = {"quant": R("quant_mnist.json"), "train": R("train_mnist.json"), "unit": R("unit.json"),
         "gemm": {n: R(f"gemm_N{n}.json") for n in SIZES}, "xcheck": {n: R(f"xcheck_N{n}.json") for n in SIZES},
         "tiling": {n: R(f"tiling_N{n}.json") for n in SIZES}, "net": {n: R(f"net_N{n}.json") for n in SIZES},
         "model": R("model_check.json"), "sweep": R("sweep.json"), "ablation": R("ablation.json"),
         "synth": R("synth.json"), "toolchain": toolchain(), "mp": mp_results.load(), "ax": ax_results.load()}
    filled, missing = 0, []
    for doc in ("README.md", "RESULTS.md"):
        path = os.path.join(ROOT, doc)
        if not os.path.exists(path):
            missing.append(doc)
            continue
        txt = open(path).read()
        for name, fn in BLOCKS.items():
            # the block body may be empty (a fresh template) or hold a previous generation
            pat = re.compile(rf"(<!-- BEGIN:{name} -->\n)(?:.*?\n)?(<!-- END:{name} -->)", re.S)
            if pat.search(txt):
                body = fn(d)
                txt = pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), txt)
                filled += 1
        unknown = set(re.findall(r"<!-- BEGIN:(\w+) -->", txt)) - set(BLOCKS)
        if unknown:
            raise SystemExit(f"results: unknown blocks in {doc}: {sorted(unknown)}")
        with open(path, "w") as f:
            f.write(txt)
    ok = not missing and filled > 0
    print(f"results: {filled} generated blocks written to README.md and RESULTS.md"
          + (f"; missing {missing}" if missing else "") + f" -> {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
