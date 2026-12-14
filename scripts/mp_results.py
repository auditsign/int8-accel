"""Project 1 plots and generated document blocks (MIXPREC_PLAN.md MP7; `make mp-results`).

Plots: docs/mp/pareto.png (accuracy against cycles per inference at N_ARR = 8, all 27
configurations, front highlighted and labelled) and docs/mp/pe_area.png (PE LUT4 for NONE, MUX,
BRICK with DSPs allowed, with -nodsp, and with the accelerator's hybrid flow).
Blocks: every `<!-- BEGIN:mp_* -->` block of README.md and RESULTS.md (BLOCKS below) is filled by
scripts/make_results.py, which imports BLOCKS from here; all numbers come from results/mp_*.json
through scripts/fmt.py (round half up). Project B's blocks are untouched.
"""
import json
import os

from scripts.fmt import num, pct, rnd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMPLS = ("NONE", "MUX", "BRICK")


def R(f):
    p = os.path.join(ROOT, "results", f)
    return json.load(open(p)) if os.path.exists(p) else None


def acc(x):
    return rnd(x, 2) + "%"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(" --- " for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def cfgs(key):
    return "/".join(key)


def load():
    return {k: R(f"mp_{k}.json") for k in ("configs", "golden", "unit", "gemm", "net", "pareto", "model_check",
                                            "synth", "stretch_s1", "stretch_s2", "stretch_s3", "pe_serial", "regress",
                                            "gemm_tests")} | \
        {"pb_cifar": R("stretch_s3.json")}     # Project B's CIFAR-10 S3 (INT8 PTQ reference)


# ----------------------------------------------------------------------------- plots
def plots(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(ROOT, "docs", "mp"), exist_ok=True)
    par = d["pareto"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=110)
    xs = {k: e["cycles"]["8"] for k, e in par["configs"].items()}
    ys = {k: e["test_acc"] for k, e in par["configs"].items()}
    off = [k for k in par["configs"] if k not in par["front_N8"]]
    ax.scatter([xs[k] for k in off], [ys[k] for k in off], s=22, color="#9aa4b1", label="configuration", zorder=2)
    fr = par["front_N8"]
    ax.plot([xs[k] for k in fr], [ys[k] for k in fr], "-o", color="#1f5fa8", ms=6, lw=1.6,
            label="Pareto front (N_ARR = 8)", zorder=3)
    for k in par["configs"]:
        # front labels alternate above / below the line so neighbouring points stay readable
        off_xy = (4, 3) if k not in fr else ((-6, 7) if fr.index(k) % 2 == 0 else (5, -11))
        ax.annotate(cfgs(k), (xs[k], ys[k]), textcoords="offset points", xytext=off_xy,
                    fontsize=6.5 if k not in fr else 7.5, color="#1f5fa8" if k in fr else "#555")
    ax.set_xlabel("accelerator cycles per inference, N_ARR = 8 (cycle model, exact vs RTL)")
    ax.set_ylabel("MNIST test accuracy, integer model (%)")
    lo, hi = min(ys.values()), max(ys.values())
    ax.set_ylim(max(lo - 0.4, 0), min(hi + 0.4, 100))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Mixed-precision configurations b_conv1/b_conv2/b_fc", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "docs", "mp", "pareto.png"))
    plt.close(fig)

    pe = d["synth"]["pe"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=110)
    w = 0.27
    flows = (("dsp", "DSPs allowed", "#a9c4e6"), ("nodsp", "-nodsp (no Booth pass)", "#5a8fd0"),
             ("hybrid", "multipliers in LUTs as in the accelerator", "#1f4f96"))
    for j, (flow, lab, col) in enumerate(flows):
        vals = [pe[i][flow]["lut4"] for i in IMPLS]
        bars = ax.bar([i + (j - 1) * w for i in range(3)], vals, w, label=lab, color=col)
        for b_, i in zip(bars, IMPLS):
            dsp = pe[i][flow]["mult18x18d"]
            ax.annotate(f"{b_.get_height():.0f}" + (f"\n+{dsp} DSP" if dsp else ""),
                        (b_.get_x() + b_.get_width() / 2, b_.get_height()), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(3))
    ax.set_xticklabels(IMPLS)
    ax.set_ylabel("LUT4 (nextpnr TRELLIS_COMB)")
    ax.set_title("One PE in a registered wrapper, ECP5 (post-route)", fontsize=10)
    ax.legend(fontsize=8)
    ax.margins(y=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "docs", "mp", "pe_area.png"))
    plt.close(fig)


# ----------------------------------------------------------------------------- blocks
def _gemm_counts(d):
    """Random-GEMM counts. MUX and BRICK run the same tests (scripts/mp_gemm.py seeds by N_ARR and mode
    only); that is checked here on the per-test rows, and the distinct counts come from the MUX sets."""
    gem, rows = d["gemm"], d.get("gemm_tests") or {}
    key = lambda r: tuple(r[:6])      # M, N, K, prec, out_prec, mode
    same = bool(rows) and all(
        [key(r) for r in rows[f"MUX_N{n}"][m]] == [key(r) for r in rows[f"BRICK_N{n}"][m]]
        for n in (4, 8, 16) for m in ("P8", "P4", "P2"))
    runs = sum(m["count"] for e in gem.values() for m in e["modes"].values())
    ok = sum(m["bitexact"] for e in gem.values() for m in e["modes"].values())
    one = {k: e for k, e in gem.items() if k.startswith("MUX")} if same else gem
    return {"same": same, "runs": runs, "ok": ok,
            "tests": sum(m["count"] for e in one.values() for m in e["modes"].values()),
            "knm": sum(m["k_not_multiple_of_pairs"] for e in one.values() for k, m in e["modes"].items() if k != "P8"),
            "nlow": sum(m["count"] for e in one.values() for k, m in e["modes"].items() if k != "P8")}


def _gemm_phrase(gc):
    """'1,800 random GEMMs, each run on MUX and on BRICK (3,600/3,600 runs bit-exact)'."""
    if gc["same"]:
        return (f"{num(gc['tests'])} random GEMMs, each run on MUX and on BRICK ({num(gc['ok'])}/{num(gc['runs'])} "
                f"runs bit-exact")
    return f"{num(gc['ok'])}/{num(gc['runs'])} random GEMM runs bit-exact (MUX and BRICK"


def _uniform(d):
    return {k: d["pareto"]["configs"][k] for k in ("888", "444", "222")}


def b_mp_headline(d):
    par, net, syn, mc = d["pareto"], d["net"], d["synth"], d["model_check"]
    u = _uniform(d)
    pe, ac, dv = syn["pe"], syn["accelerator"], syn["derived"]
    fr = par["front_N8"]
    best = max(par["configs"].values(), key=lambda e: e["test_acc"])
    gc = _gemm_counts(d)
    nh = ac["NONE_hybrid"]
    ips_nh = nh["fmax_mhz_median"] * 1e6 / u["888"]["cycles"]["8"]     # 8/8/8 on NONE, hybrid flow
    return "\n".join([
        f"- **Accuracy vs cycles (27 configurations, integer model on 10,000 MNIST test images):** 8/8/8 "
        f"{acc(u['888']['test_acc'])} at {num(u['888']['cycles']['8'])} cycles per inference (N_ARR = 8), 4/4/4 "
        f"{acc(u['444']['test_acc'])} at {num(u['444']['cycles']['8'])}, 2/2/2 {acc(u['222']['test_acc'])} at "
        f"{num(u['222']['cycles']['8'])} (a {rnd(u['222']['speedup_vs_888']['8'], 2)}x cycle speed-up over 8/8/8); "
        f"{len(fr)} configurations on the Pareto front; most accurate: {cfgs(''.join(map(str, best['cfg'])))} "
        f"{acc(best['test_acc'])}.",
        f"- **Bit-exact:** {_gemm_phrase(gc)}; P8, P4, P2; N_ARR = 4, 8, 16) and "
        f"{net['bitexact_inferences']}/{net['total_inferences']} full-network inferences ({len(net['configs'])} "
        f"configurations x {net['images']} images, N_ARR = {net['n_arr']}, BRICK), layer by layer against "
        f"`ml/mp/int_mp.py`; cycle model max error {rnd(mc['max_cycle_error_pct'], 3)}%.",
        f"- **PE area (one PE, ECP5, nextpnr LUT4, multipliers in LUTs mapped as inside the accelerator: hybrid "
        f"flow, Yosys Booth pass):** NONE {num(pe['NONE']['hybrid']['lut4'])}, MUX {num(pe['MUX']['hybrid']['lut4'])} "
        f"({rnd(pe['MUX']['hybrid']['lut4_vs_none'], 2)}x), BRICK {num(pe['BRICK']['hybrid']['lut4'])} "
        f"({rnd(pe['BRICK']['hybrid']['lut4_vs_none'], 2)}x); with plain `-nodsp` (no Booth pass) "
        f"{num(pe['NONE']['nodsp']['lut4'])}, {num(pe['MUX']['nodsp']['lut4'])} and "
        f"{num(pe['BRICK']['nodsp']['lut4'])}. Full accelerator "
        f"N_ARR = 8 with the PE multipliers in LUTs in both (hybrid flow): NONE {num(ac['NONE_hybrid']['lut4'])} "
        f"LUT4 at {rnd(ac['NONE_hybrid']['fmax_mhz_median'])} MHz, BRICK {num(ac['BRICK']['lut4'])} LUT4 "
        f"({rnd(ac['BRICK']['lut4_vs_none_hybrid'], 2)}x) at {rnd(ac['BRICK']['fmax_mhz_median'])} MHz; NONE with "
        f"one DSP per PE: {num(ac['NONE']['lut4'])} LUT4 + {ac['NONE']['mult18x18d']} DSP at "
        f"{rnd(ac['NONE']['fmax_mhz_median'])} MHz (nextpnr post-route estimates, median of 5 seeds).",
        # cycles alone overstate the gain: BRICK's Fmax estimate is below NONE's, so convert to time per inference
        f"- **Inferences per second (accelerator only, at each build's median Fmax estimate):** 2/2/2 on BRICK "
        f"{num(dv['BRICK']['inferences_per_s']['222'])} at {rnd(dv['BRICK']['fmax_mhz_median'])} MHz vs 8/8/8 on "
        f"NONE {num(dv['NONE']['inferences_per_s']['888'])} at {rnd(dv['NONE']['fmax_mhz_median'])} MHz: "
        f"{rnd(dv['BRICK']['inferences_per_s']['222'] / dv['NONE']['inferences_per_s']['888'], 2)}x, less than "
        f"the {rnd(u['222']['speedup_vs_888']['8'], 2)}x cycle ratio because BRICK clocks lower. Against NONE built "
        f"with the hybrid flow ({rnd(nh['fmax_mhz_median'])} MHz, {num(ips_nh)} inferences/s): "
        f"{rnd(dv['BRICK']['inferences_per_s']['222'] / ips_nh, 2)}x.",
    ])


def b_mp_verification(d):
    g, u, gem, net, mc = d["golden"], d["unit"], d["gemm"], d["net"], d["model_check"]
    rows = []
    cc = g["cross_check"]
    rows.append(("Golden model vs Project B", f"`int_mp` with 8/8/8 vs `int_ref.run_network`: logits "
                 f"{'identical' if cc['identical'] else 'DIFFERENT'} on {num(cc['images'])} images; `quant_mp` 8/8/8 "
                 f"export: integer arrays "
                 f"{'identical to' if cc['build_888_equals_project_b'] else 'DIFFERENT from'} Project B's, "
                 "float scales equal to a relative 1e-12",
                 "PASS" if cc["identical"] and cc["build_888_equals_project_b"] else "FAIL"))
    st = g["self_test"]
    rows.append(("Lane semantics self-test", "random vectors vs an independent Python-integer formulation: "
                 + ", ".join(f"{m} {num(v['vectors'])} vectors, {v['mismatches']} mismatches" for m, v in st.items()),
                 "PASS" if g["pass"] else "FAIL"))
    for impl, e in u["variants"].items():
        rows.append((f"Exhaustive multiplier, {impl}", f"all {num(e['pairs_per_mode'])} (a, b) pairs in each of P8, "
                     "P4, P2 and the reserved 11: " + ", ".join(f"{m} {v['mismatches']}" for m, v in e.items()
                                                               if isinstance(v, dict)) + " mismatches",
                     "PASS" if all(v["mismatches"] == 0 for v in e.values() if isinstance(v, dict)) else "FAIL"))
    gc = _gemm_counts(d)
    rows.append(("Random GEMMs", f"{_gemm_phrase(gc)}): 200 per mode x 3 modes x N_ARR = 4, 8, 16; K not a "
                 f"multiple of the packing factor in {num(gc['knm'])} of the {num(gc['nlow'])} P4/P2 tests; random "
                 "ReLU, RAW and OUT_PREC (incl. the reserved 11)", "PASS" if gc["ok"] == gc["runs"] else "FAIL"))
    dpass = sum(e["directed"]["pass"] for e in gem.values())
    rows.append(("Directed PREC = 11 / STATUS.ERR", f"{dpass}/{len(gem)} builds: all-zero C in INT8 and RAW over "
                 "pre-filled C, ERR set / W1C / cleared by START and SOFT_RESET, next legal GEMM bit-exact",
                 "PASS" if dpass == len(gem) else "FAIL"))
    xc = [e["xcheck"] for e in gem.values() if "xcheck" in e]
    rows.append(("Icarus vs Verilator", " + ".join(f"{x['identical']}/{x['cases']}" for x in xc) +
                 " mixed-mode GEMMs (MUX, BRICK at N_ARR = 8): C and PERF identical",
                 "PASS" if all(x["identical"] == x["cases"] for x in xc) else "FAIL"))
    rows.append(("Full network", f"{net['bitexact_inferences']}/{net['total_inferences']} inferences bit-exact layer "
                 f"by layer (A, C, pooled output, logits): {len(net['configs'])} configurations x {net['images']} "
                 f"images, N_ARR = {net['n_arr']}, {net['impl']}", "PASS" if net["pass"] else "FAIL"))
    rows.append(("Cycle model", f"{num(mc['gemms_exact'])}/{num(mc['gemms'])} GEMM runs"
                 + (" (the tests above on MUX and on BRICK)" if gc["same"] else "") + f" and {mc['net_layers_exact']}/"
                 f"{mc['net_layers']} network layers exact (cycles, MAC_ACTIVE, stalls); max error "
                 f"{rnd(mc['max_cycle_error_pct'], 3)}% (limit {rnd(mc['limit_pct'], 0)}%)",
                 "PASS" if mc["pass"] else "FAIL"))
    rg = d.get("regress")
    if rg:      # the recorded `make regress` run (results/mp_regress.json, scripts/regress_record.py)
        c = {x["step"]: x for x in rg["checks"]}
        gm = [c[f"gemm_N{n}"] for n in (4, 8, 16)]
        nt, ut, li = c["net_N8"], c["unit"], c["lint"]
        par = ", ".join(f"{k} = {v}" for k, v in rg["rtl_param_defaults"].items())
        tags = f" ({', '.join(rg['tags_at_commit'])})" if rg["tags_at_commit"] else ""
        wt = (f"; uncommitted at run time: {', '.join(rg['worktree_changes'])}" if rg["worktree_changes"] else "")
        rows.append((
            "Project B regression, MP_IMPL = NONE",
            f"`make regress` on commit {rg['commit_short']}{tags}, {rg['date'][:10]}{wt}; RTL parameters at their "
            f"defaults ({par}): unit {ut['passed']}/{ut['checks']} checks, lint {li['clean']}/{li['runs']} runs "
            f"clean, random GEMMs " + " + ".join(f"{g['bit_exact']}/{g['tests']}" for g in gm) + " bit-exact "
            "(N_ARR = 4, 8, 16) with cycles, MAC_ACTIVE and stalls identical to Project B's committed results in "
            + " + ".join(f"{g['perf_identical_to_committed']}/{g['tests']}" for g in gm) + f"; network N_ARR = "
            f"{nt['n_arr']}: {nt['logits_match']}/{nt['images']} images, every layer "
            f"{'bit-exact' if nt['layers_bitexact'] else 'NOT bit-exact'}, {num(nt['cycles_per_inference'])} "
            f"cycles per inference, per-layer PERF "
            f"{'identical' if nt['same_layer_perf_as_committed'] else 'DIFFERENT'} and predictions "
            f"{'identical' if nt['same_images_as_committed'] else 'DIFFERENT'} vs the committed results",
            "PASS" if rg["status"] == "PASS" and rg["identical_to_committed"] else "FAIL"))
    return table(("Level", "What", "Result"), rows)


def b_mp_configs(d):
    par = d["pareto"]
    conf = d["configs"]["configs"]
    rows = []
    for k, e in sorted(par["configs"].items(), key=lambda kv: kv[1]["cycles"]["8"]):
        c = conf[",".join(k)]
        rows.append((cfgs(k), acc(e["test_acc"]), c["epochs"], num(e["weight_bytes"]), num(e["cycles"]["4"]),
                     num(e["cycles"]["8"]), num(e["cycles"]["16"]), rnd(e["speedup_vs_888"]["8"], 2) + "x",
                     num(e["bytes_per_inference"]), "yes" if e["on_front"] else ""))
    return table(("b1/b2/b3", "Accuracy", "QAT epochs", "Weight bytes", "Cycles N4", "Cycles N8", "Cycles N16",
                  "vs 8/8/8 (N8)", "Bytes / inference", "Front"), rows)


def b_mp_net(d):
    net = d["net"]
    rows = []
    for k, c in net["configs"].items():
        rows.append((cfgs(k), f"{c['inferences_bitexact']}/{net['images']}", f"{c['predictions_match']}/{net['images']}",
                     f"{c['rtl_correct_on_sample']}/{net['images']}", num(c["cycles_per_inference"]),
                     num(c["model_cycles_per_inference"]), num(c["bytes_per_inference"])))
    return table(("b1/b2/b3", "Bit-exact (layer by layer)", "Predictions = int_mp", "Correct on sample",
                  "RTL cycles / inference", "Model", "Bytes / inference"), rows)


def b_mp_synth(d):
    s = d["synth"]
    pe, ac, dv = s["pe"], s["accelerator"], s["derived"]
    rows = []
    for i in IMPLS:
        for flow, lab in (("dsp", "DSPs allowed"), ("nodsp", "-nodsp"),
                          ("hybrid", "hybrid (as in the accelerator)")):
            e = pe[i].get(flow)
            if not e:
                continue
            # no ratio with DSPs allowed: each PE uses a different number of DSPs
            rows.append((i, lab, num(e["lut4"]), num(e["flip_flops"]), e["mult18x18d"], rnd(e["fmax_mhz_median"]),
                         rnd(e["lut4_vs_none"], 2) + "x" if flow != "dsp" else ""))
    t1 = table(("PE", "Flow", "LUT4", "FF", "MULT18X18D", "Fmax MHz (median)", "LUT4 vs NONE (same flow)"), rows)
    rows = []
    for i, lab in (("NONE", "NONE"), ("NONE_hybrid", "NONE (hybrid flow forced)"), ("BRICK", "BRICK")):
        e = ac[i]
        rows.append((lab, num(e["lut4"]), num(e["flip_flops"]), e["mult18x18d"], e["ebr"], rnd(e["fmax_mhz_median"]),
                     f"{rnd(e['fmax_mhz_worst'])}-{rnd(e['fmax_mhz_best'])}",
                     "hybrid: PE multipliers in LUTs" if e.get("dsp_fallback") else "default (PE multipliers on DSPs)",
                     rnd(e["lut4_vs_none_hybrid"], 2) + "x" if "lut4_vs_none_hybrid" in e else
                     ("1.00x" if i == "NONE_hybrid" else "")))
    t2 = table(("Accelerator N_ARR = 8", "LUT4", "FF", "MULT18X18D", "EBR", "Fmax MHz (median)", "Seed range", "DSP mapping",
                "LUT4 vs NONE hybrid"), rows)
    rows = []
    for i in ("NONE", "BRICK"):
        if i not in dv:
            continue
        for m, g in dv[i]["peak_gops"].items():
            rows.append((i, m, rnd(g, 2)))
    t3 = table(("Accelerator", "Mode", "Peak GOPS (2 N^2 pairs Fmax)"), rows)
    rows = [(cfgs(k), num(v)) for k, v in dv["BRICK"]["inferences_per_s"].items()] if "BRICK" in dv else []
    t4 = table(("Front configuration (BRICK, N_ARR = 8)", "Inferences / s"), rows)
    return "\n\n".join([t1, t2, t3, t4]) + (f"\n\n- Fmax: {s['fmax_label']}.\n- Peak GOPS and inferences/s: "
                                           f"{dv['label']}.\n- Source: {s['source']}.")


def b_mp_resume(d):
    par, net, syn, mc, gem = d["pareto"], d["net"], d["synth"], d["model_check"], d["gemm"]
    u = _uniform(d)
    pe = syn["pe"]
    gc = _gemm_counts(d)
    return "\n".join([
        f"1. Designed a runtime-reconfigurable 8/4/2-bit PE for a systolic-array accelerator in Verilog (a "
        f"bit-brick array of 16 2-bit multipliers, and a muxed alternative); multipliers exhaustively verified, "
        f"and bit-exact on {num(gc['tests'])} random GEMMs"
        + (" (on both PE designs)" if gc["same"] else "") + f" and {net['bitexact_inferences']} full MNIST inferences; "
        f"{rnd(u['222']['speedup_vs_888']['8'], 2)}x fewer accelerator cycles per inference at 2/2/2 than at "
        f"8/8/8 (N_ARR = 8).",
        f"2. Ran mixed-precision QAT over all 27 per-layer 8/4/2-bit configurations of an MNIST CNN "
        f"(TWN ternary weights at 2 bits) and built the accuracy-versus-cycles Pareto front from a cycle model "
        f"that is exact against the RTL ({rnd(mc['max_cycle_error_pct'], 3)}% max error over "
        f"{num(mc['gemms'])} GEMM runs and every network layer); 4/4/4 {acc(u['444']['test_acc'])} vs 8/8/8 "
        f"{acc(u['888']['test_acc'])}.",
        f"3. Measured the area cost of runtime precision on Lattice ECP5 (Yosys + nextpnr post-route estimates, "
        f"multipliers in LUTs as in the full accelerator): one PE grows from {num(pe['NONE']['hybrid']['lut4'])} LUT4 "
        f"(INT8 only) to {num(pe['MUX']['hybrid']['lut4'])} (muxed, {rnd(pe['MUX']['hybrid']['lut4_vs_none'], 2)}x) "
        f"and {num(pe['BRICK']['hybrid']['lut4'])} (bit-brick, {rnd(pe['BRICK']['hybrid']['lut4_vs_none'], 2)}x).",
    ])


def b_mp_stretch(d):
    s1, s2, s3 = d.get("stretch_s1"), d.get("stretch_s2"), d.get("stretch_s3")
    rows = []
    if s1:
        sm = s1["summary"]
        rows.append(("S1", "Bit Fusion-style wider lanes (model only)", "done (model)",
                     f"2/2/2 at N_ARR = 8: {num(sm['222_N8_cycles']['lane8'])} cycles with 8-bit lanes, "
                     f"{num(sm['222_N8_cycles']['lane16'])} with 16-bit lanes (8 P2 pairs), "
                     f"{num(sm['222_N8_cycles']['fusion'])} with 16 P2 pairs, which need "
                     f"{sm['222_N8_peak_stream_bw']['fusion']} B/cycle of A+B stream bandwidth vs "
                     f"{sm['222_N8_peak_stream_bw']['lane8']}"))
    if s2:
        c = s2["configs"]
        rows.append(("S2", "Bit-serial PE (weights walked bit by bit)", "done (PE RTL + model)",
                     f"PE {num(s2['serial_pe']['lut4'])} LUT4 (no result-drain path) vs BRICK "
                     f"{num(s2['pe_nodsp']['BRICK']['lut4'])} (-nodsp); "
                     f"N_ARR = 8 cycles serial / BRICK: 8/8/8 {num(c['888']['cycles_serial'])} / "
                     f"{num(c['888']['cycles_brick'])}, 2/2/2 {num(c['222']['cycles_serial'])} / "
                     f"{num(c['222']['cycles_brick'])}"))
    if s3:
        rows.append(("S3", "CIFAR-10 configuration search", s3.get("status", ""), s3.get("summary", "")))
    return table(("#", "Goal", "Status", "Result"), rows) if rows else "(no stretch results)"


def b_mp_stretch_detail(d):
    out = []
    s1 = d.get("stretch_s1")
    if s1:
        rows = []
        for k in ("888", "444", "222", "424", "224"):
            e = s1["configs"][k]
            rows.append((cfgs(k), acc(e["test_acc"]),
                         *(num(e[x]["8"]["cycles"]) for x in ("lane8", "lane16", "fusion")),
                         rnd(e["speedup_fusion_vs_lane8"]["8"], 2) + "x",
                         *(num(e[x]["8"]["bytes"]) for x in ("lane8", "fusion")),
                         *(f"{e[x]['8']['peak_stream_bw_bytes_per_cycle']}" for x in ("lane8", "lane16", "fusion"))))
        out.append("**S1, Bit Fusion-style lanes (model only, N_ARR = 8).** lane8 is the built design (pairs 1/2/4); "
                   "lane16 has 16-bit A and B lanes (pairs 1/4/8); fusion has pairs 1/4/16, which needs 32-bit lanes "
                   "at P2. Stream bandwidth = peak A+B buffer bytes per cycle while streaming.\n\n" + table(
            ("b1/b2/b3", "Accuracy", "Cycles lane8", "Cycles lane16", "Cycles fusion", "fusion vs lane8",
             "Bytes lane8", "Bytes fusion", "B/cycle lane8", "B/cycle lane16", "B/cycle fusion"), rows))
    s2 = d.get("stretch_s2")
    if s2:
        pes = s2["pe_nodsp"]
        rows = [(k, num(v["lut4"]), rnd(v["fmax_mhz_median"])) for k, v in pes.items()]
        t = table(("PE (-nodsp)", "LUT4", "Fmax MHz (median)"), rows)
        rows = []
        for k in ("888", "444", "222"):
            e = s2["configs"][k]
            rows.append((cfgs(k), num(e["cycles_brick"]), num(e["cycles_serial"]), rnd(e["serial_over_brick"], 2) + "x",
                         num(e["lut4_cycles_brick"]), num(e["lut4_cycles_serial"])))
        u = s2["unit_test"]["modes"]
        out.append("**S2, bit-serial PE (weights walked MSB plane first).** Unit test: " + ", ".join(
            f"{m} {num(v['products'])} products + {num(v['dots'])} dot products, "
            f"{v['product_mismatches'] + v['dot_mismatches']} mismatches" for m, v in u.items())
            + ". Area is the PE alone and not like-for-like: the serial PE has no result-drain path (Project B's "
              "PE, inside the other figures, has a 32-bit drain mux) and would also need its per-plane controls "
              "(neg, dbl) broadcast, so its LUT4 figure is a lower bound. Cycles are modelled (k_steps = b x K), not "
              "simulated in an array.\n\n" + t
            + "\n\n" + table(("b1/b2/b3", "Cycles BRICK (N8)", "Cycles serial (N8)", "Serial / BRICK",
                              "PE LUT4 x cycles, BRICK", "PE LUT4 x cycles, serial"), rows))
    s3 = d.get("stretch_s3")
    if s3:
        c = s3["configs"]
        rows = [(cfgs(k), acc(c[k]["test_acc"]), c[k]["epochs"], num(c[k]["cycles_N8"])) for k in s3["front_N8"]]
        rtl = "; ".join(f"{cfgs(k)}: {r['logits_match']}/{s3['rtl_images']} logits match, {r['cycles_per_inference']:,} "
                        f"cycles (model {r['model_cycles']:,})" for k, r in s3["rtl"].items())
        u = {k: c[k] for k in ("888", "444", "222")}
        pb = d.get("pb_cifar") or {}
        pb_txt = f"; Project B's INT8 PTQ of the same network: {acc(pb['int8_test_acc'])}" if pb else ""
        e0 = min(v["epochs"] for v in c.values())
        ext = [k for k, v in c.items() if v["epochs"] > e0]
        low = [k for k, v in c.items() if v["collapsed"]]
        out.append(f"**S3, CIFAR-10 ({s3['mapping']}).** 8/8/8 {acc(u['888']['test_acc'])}, 4/4/4 "
                   f"{acc(u['444']['test_acc'])}, 2/2/2 {acc(u['222']['test_acc'])} (integer model, 10,000 test images"
                   f"{pb_txt}). QAT ran {e0} epochs per configuration; the MNIST extra-epoch rule, applied unchanged "
                   f"(integer validation accuracy below 95% with a 2-bit layer), gave {len(ext)} configurations "
                   f"{max(v['epochs'] for v in c.values())} epochs"
                   + (", every configuration with a 2-bit layer. " if set(ext) == {k for k in c if "2" in k} else ". ")
                   + (f"{len(low)} configurations stay below 50% ({', '.join(cfgs(k) for k in low)}). " if low else "")
                   + (f"8/8/8 at N_ARR = 8 takes {num(u['888']['cycles_N8'])} cycles per inference, the same as "
                      "Project B's INT8 CIFAR-10 run. " if pb and pb["per_inference"]["cycles"] == u["888"]["cycles_N8"]
                      else "")
                   + f"RTL (N_ARR = {s3['n_arr']}, BRICK, first {s3['rtl_images']} test images): {rtl}. The host "
                   "issues conv1 and conv2 as two sub-GEMMs each at every width: at 8 bits they do not fit the default "
                   "buffers, and host/tiling.py sizes the split on the unpacked K, so the 4- and 2-bit layers are split "
                   "too although their packed operands would fit (the overhead is in both the RTL and the model "
                   "cycles). Front at N_ARR = 8:\n\n"
                   + table(("b1/b2/b3", "Accuracy", "QAT epochs", "Cycles N8 (model)"), rows))
    return "\n\n".join(out) if out else "(no stretch results)"


BLOCKS = {"mp_headline": b_mp_headline, "mp_verification": b_mp_verification, "mp_configs": b_mp_configs,
          "mp_net": b_mp_net, "mp_synth": b_mp_synth, "mp_resume": b_mp_resume, "mp_stretch": b_mp_stretch,
          "mp_stretch_detail": b_mp_stretch_detail}


def main():
    d = load()
    plots(d)
    print("mp-results: docs/mp/pareto.png, docs/mp/pe_area.png written; blocks are filled by make results")


if __name__ == "__main__":
    main()
