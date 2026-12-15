"""Project 3 plots and generated document blocks (APPROX_PLAN.md AX7; `make ax-results`).

Plots: docs/ax/pareto.png (MNIST test accuracy against PE LUT4, -nodsp, one point per multiplier
before and after error-aware fine-tuning, joined by an arrow) and docs/ax/rc_search.png (held-out
accuracy against the LUT cost proxy for the 64 DRUM_RC per-layer configurations, front highlighted,
RTL picks marked).
Reads only results/ax_*.json, except ax_noise (the cross-project synthesis-noise line), which also reads
Project B's results/synth.json and Project 1's results/mp_synth.json.
Blocks: every `<!-- BEGIN:ax_* -->` block of README.md and RESULTS.md (BLOCKS below) is filled by
scripts/make_results.py, which imports BLOCKS from here; every number comes from results/ax_*.json
through scripts/fmt.py (round half up). Earlier projects' blocks are untouched.
"""
import json
import os

from scripts.fmt import num, pct, rnd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ("EXACT", "TRUNC4", "TRUNC6", "TRUNC8", "MITCHELL", "DRUM3", "DRUM4", "DRUM5", "DRUM_RC")
FIXED = NAMES[:-1]


def R(f):
    p = os.path.join(ROOT, "results", f)
    return json.load(open(p)) if os.path.exists(p) else None


def acc(x):
    return rnd(x, 2) + "%"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(" --- " for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def kcfg(key):
    return "/".join(key)


def load():
    d = {k: R(f"ax_{k}.json") for k in ("errors", "unit", "accuracy", "gemm", "net", "rc_search", "synth",
                                        "ablation", "stretch_s1", "stretch_s2", "stretch_s3")}
    return d


def lut(d, name, flow="nodsp"):
    return d["synth"]["pe"][name][flow]["lut4"]


# ----------------------------------------------------------------------------- plots
def plots(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(ROOT, "docs", "ax"), exist_ok=True)
    accd = d["accuracy"]["multipliers"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=110)
    cols = {"EXACT": "#333333", "TRUNC4": "#8fb3de", "TRUNC6": "#4f86c6", "TRUNC8": "#1f4f96",
            "MITCHELL": "#c25b56", "DRUM3": "#9ccf8f", "DRUM4": "#5aa64a", "DRUM5": "#2f6f24"}
    for n in FIXED:
        x = lut(d, n)
        b, a = accd[n]["before_test_acc"], accd[n]["after_test_acc"]
        ax.scatter([x], [b], s=30, facecolors="none", edgecolors=cols[n], zorder=3)
        ax.scatter([x], [a], s=34, color=cols[n], zorder=4, label=n)
        if abs(a - b) > 1e-9:
            ax.annotate("", (x, a), (x, b), arrowprops=dict(arrowstyle="->", color=cols[n], lw=1.1), zorder=2)
        off = {"DRUM5": (5, -11), "EXACT": (5, 3)}.get(n, (5, 3))     # DRUM5 sits next to TRUNC4
        ax.annotate(n, (x, a), textcoords="offset points", xytext=off, fontsize=7.5, color=cols[n])
    ax.set_xlabel("PE LUT4, ECP5 synth_ecp5 -nodsp (nextpnr TRELLIS_COMB)")
    ax.set_ylabel("MNIST test accuracy, integer model (%)")
    ax.set_title("Multipliers: before (open) and after (filled) error-aware fine-tuning", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "docs", "ax", "pareto.png"))
    plt.close(fig)

    rc = d["rc_search"]
    ent = rc["entries"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=110)
    off = [k for k in ent if not ent[k]["on_front"]]
    ax.scatter([ent[k]["cost_vs_exact"] for k in off], [ent[k]["val_acc"] for k in off], s=20, color="#9aa4b1",
               label="configuration", zorder=2)
    fr = rc["front"]
    ax.plot([ent[k]["cost_vs_exact"] for k in fr], [ent[k]["val_acc"] for k in fr], "-o", color="#1f5fa8", ms=5,
            lw=1.5, label="front", zorder=3)
    for k in fr:
        ax.annotate(kcfg(k), (ent[k]["cost_vs_exact"], ent[k]["val_acc"]), textcoords="offset points",
                    xytext=(4, 4), fontsize=7, color="#1f5fa8")
    ref = ent["888"]
    ax.annotate("8/8/8 (all exact)", (ref["cost_vs_exact"], ref["val_acc"]), textcoords="offset points",
                xytext=(-80, 8), fontsize=7, color="#333", arrowprops=dict(arrowstyle="-", color="#999", lw=0.8))
    pk = rc["rtl_points"]
    ax.scatter([ent[k]["cost_vs_exact"] for k in pk], [ent[k]["val_acc"] for k in pk], s=90, facecolors="none",
               edgecolors="#c2410c", lw=1.5, label="RTL check (100 images)", zorder=4)
    ax.set_xlabel("cost proxy, hypothetical (a fixed-k array per layer): sum over layers of MACs x PE LUT4 at\n"
                  f"that layer's k, relative to 8/8/8. The run-time DRUM_RC PE itself is "
                  f"{rnd(lut(d, 'DRUM_RC') / lut(d, 'EXACT'), 2)}x EXACT's -nodsp LUT4", fontsize=9)
    ax.set_ylabel("held-out accuracy (seen in base training), %")
    ax.set_title("DRUM_RC per-layer k (conv1/conv2/fc), 1 epoch error-aware fine-tuning each", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "docs", "ax", "rc_search.png"))
    plt.close(fig)


# ----------------------------------------------------------------------------- blocks
def _signed(x, digits=2):
    return ("+" if x >= 0 else "-") + rnd(abs(x), digits)


def _best_rc(d):
    """The RTL-checked DRUM_RC configuration with the lowest cost proxy (the picks are near-exact)."""
    rc = d["rc_search"]
    return min(rc["rtl_points"], key=lambda k: rc["entries"][k]["cost_proxy"])


def _match_rc(d):
    """Lowest-cost configuration (8/8/8 excluded) whose held-out accuracy (training images 55,000..59,999:
    held out from fine-tuning, seen in base training) is at least 8/8/8's."""
    ent = d["rc_search"]["entries"]
    ok = [k for k, e in ent.items() if k != "888" and e["val_acc"] >= ent["888"]["val_acc"]]
    return min(ok, key=lambda k: (ent[k]["cost_proxy"], k)) if ok else None


HO = "held out from fine-tuning (seen in base training)"


def _se(d):
    return d["ablation"]["standard_error_points_at_98_5"]


def _gemm_tot(d):
    g = d["gemm"]
    return (sum(e["count"] for e in g.values()), sum(e["bitexact"] for e in g.values()),
            sum(e["cycle_model_exact"] for e in g.values()))


def _net_tot(d):
    m = d["net"]["multipliers"]
    return sum(e["images"] for e in m.values()), sum(e["inferences_bitexact"] for e in m.values())


def _pe_phrase(d, n, flow="nodsp"):
    """'DRUM4 284 (-24.1%) at 62.6 MHz' against EXACT in the same flow."""
    e, b = d["synth"]["pe"][n][flow], d["synth"]["pe"]["EXACT"][flow]
    ch = e["lut4"] / b["lut4"] - 1
    sign = "-" if ch < 0 else "+"
    return f"{n} {num(e['lut4'])} ({sign}{pct(abs(ch))}) at {rnd(e['fmax_mhz_median'], 1)} MHz"


def _booth_smaller(d):
    pe = d["synth"]["pe"]
    base = pe["EXACT"]["booth"]["lut4"]
    return [n for n in NAMES[1:] if pe[n]["booth"]["lut4"] < base]


def b_ax_headline(d):
    a, s = d["accuracy"]["multipliers"], d["synth"]
    pe = s["pe"]
    rc = d["rc_search"]
    best = _best_rc(d)
    be = rc["entries"][best]
    ex = rc["entries"]["888"]
    gt, gok, _ = _gemm_tot(d)
    nt, nok = _net_tot(d)
    rcp = d["net"]["rc_points"]
    rct = sum(e["images"] for e in rcp.values())
    rok = sum(e["inferences_bitexact"] for e in rcp.values())
    acc_rows = ", ".join(f"{n} {acc(a[n]['before_test_acc'])} -> {acc(a[n]['after_test_acc'])}" for n in FIXED)
    ex_n, ex_b = pe["EXACT"]["nodsp"], pe["EXACT"]["booth"]
    rcn = pe["DRUM_RC"]["nodsp"]
    smaller = _booth_smaller(d)
    booth = " and ".join(f"{n} ({num(pe[n]['booth']['lut4'])})" for n in smaller) or "none"
    lines = [
        f"- **Accuracy before -> after error-aware fine-tuning (integer model, 10,000 MNIST test images):** {acc_rows}. "
        f"EXACT, fine-tuned the same way, is the control for the extra training.",
        f"- **PE area and speed (one PE, ECP5, `synth_ecp5 -nodsp`, nextpnr LUT4, median Fmax of 5 seeds; change vs "
        f"EXACT {num(ex_n['lut4'])} LUT4 at {rnd(ex_n['fmax_mhz_median'], 1)} MHz):** "
        + ", ".join(_pe_phrase(d, n) for n in FIXED[1:]) +
        f". DRUM_RC (k = 8, 5, 4, 3 at run time) is larger than EXACT: {num(rcn['lut4'])} LUT4 "
        f"({'+' if rcn['lut4'] >= ex_n['lut4'] else '-'}{pct(abs(rcn['lut4'] / ex_n['lut4'] - 1))}) at "
        f"{rnd(rcn['fmax_mhz_median'], 1)} MHz. Every approximate PE has a lower Fmax estimate than EXACT. "
        f"Against Yosys's Booth-mapped exact multiplier (Project B's soft-multiplier flow: EXACT "
        f"{num(ex_b['lut4'])} LUT4 at {rnd(ex_b['fmax_mhz_median'], 1)} MHz), only {booth} are smaller in the same flow.",
    ]
    accel = s.get("accelerator", {})
    if accel:
        e, d4, rcx, ed = accel["EXACT_nodsp"], accel["DRUM4_nodsp"], accel["DRUM_RC_nodsp"], accel["EXACT_dsp"]
        lines.append(
            f"- **Accelerator N_ARR = 8 (ECP5, `-nodsp`, nextpnr post-route, median of 5 seeds):** EXACT "
            f"{num(e['lut4'])} LUT4 at {rnd(e['fmax_mhz_median'], 1)} MHz, DRUM4 {num(d4['lut4'])} LUT4 "
            f"({rnd(d4['lut4_vs_exact_nodsp'], 2)}x) at {rnd(d4['fmax_mhz_median'], 1)} MHz, DRUM_RC {num(rcx['lut4'])} "
            f"LUT4 ({rnd(rcx['lut4_vs_exact_nodsp'], 2)}x) at {rnd(rcx['fmax_mhz_median'], 1)} MHz; EXACT with DSPs: "
            f"{num(ed['lut4'])} LUT4 + {ed['mult18x18d']} DSP at {rnd(ed['fmax_mhz_median'], 1)} MHz.")
    match = _match_rc(d)
    mt = rc["entries"][match] if match else None
    lines += [
        f"- **DRUM_RC per-layer search (64 configurations, k for conv1/conv2/fc, front on accuracy on training images "
        f"55,000-59,999, {HO}):** lowest-cost RTL pick {kcfg(best)}: test {acc(be['test_acc'])} vs 8/8/8 "
        f"{acc(ex['test_acc'])} ({_signed(be['test_acc'] - ex['test_acc'], 2)} points), at {pct(be['cost_vs_exact'])} "
        f"of 8/8/8's LUT cost proxy"
        + (f"; {kcfg(match)}: test {acc(mt['test_acc'])} ({_signed(mt['test_acc'] - ex['test_acc'], 2)} points, within "
           f"noise: one standard error is about {rnd(_se(d), 2)} points on 10,000 images) at {pct(mt['cost_vs_exact'])}"
           if mt else "")
        + " (the cost proxy is hypothetical: a fixed-k array per layer). " + rc_actual_cost(d),
        f"- **Bit-exact:** all 9 multipliers exhaustively against their product tables (65,536 pairs each, DRUM_RC at all "
        f"4 settings); {num(gok)}/{num(gt)} random GEMMs; {num(nok)}/{num(nt)} full-network inferences "
        f"(100 per multiplier) and {num(rok)}/{num(rct)} for {len(d['net']['rc_points'])} DRUM_RC configurations with AXK "
        f"set per layer, layer by layer "
        f"against `ml/ax/int_ax.py`; cycle counts equal Project B's.",
    ]
    return "\n".join(lines)


def b_ax_errors(d):
    e = d["errors"]
    m = e["multipliers"]
    rows = []
    for n in FIXED[1:]:
        ex, mn = m[n]["exhaustive"], m[n]["mnist"]
        rows.append([n, rnd(ex["med"], 2), pct(ex["mred"], 2), pct(ex["nmed"], 3), num(ex["max_abs"]),
                     rnd(ex["bias"], 2), _signed(ex["magnitude_bias"], 2), _signed(100 * ex["signed_mre"], 2) + "%",
                     pct(ex["error_rate"], 1), rnd(mn["med"], 2), pct(mn["mred"], 2), rnd(mn["bias"], 2),
                     _signed(mn["magnitude_bias"], 2), _signed(100 * mn["signed_mre"], 2) + "%", pct(mn["error_rate"], 1)])
    out = [table(["Multiplier", "MED", "MRED", "NMED", "max abs", "signed-product bias (about 0 by symmetry)",
                  "magnitude bias", "signed MRE", "error rate", "MNIST MED", "MNIST MRED", "MNIST signed-product bias",
                  "MNIST magnitude bias", "MNIST signed MRE", "MNIST error rate"], rows)]
    tc = e["trunc_compensation_signed"]
    t8 = tc["TRUNC8"]
    others = ", ".join(f"{n} {c['c_t']} vs {c['c_signed']}" for n, c in tc.items() if n != "TRUNC8")
    out.append(f"Known limitation (TRUNC compensation): `C_t` is the expected value of the dropped bits for "
               f"operands uniform over the unsigned core's range 0..255, but the sign-magnitude wrapper feeds "
               f"magnitudes of at most 128 and applies the core only when both are non-zero. Over those operands the "
               f"expected dropped value for TRUNC8 is {rnd(t8['expected_dropped_signed_nonzero'], 2)}, so the matching "
               f"constant would be {t8['c_signed']}, not {t8['c_t']}: magnitude bias "
               f"{_signed(t8['magnitude_bias_with_c_signed'], 2)} instead of "
               f"{_signed(m['TRUNC8']['exhaustive']['magnitude_bias'], 2)}, MED {rnd(t8['med_with_c_signed'], 2)} "
               f"instead of {rnd(m['TRUNC8']['exhaustive']['med'], 2)} (exhaustive). The other constants are close "
               f"({others}). TRUNC8 is kept as built; `results/ax_errors.json` (`trunc_compensation_signed`).")
    return "\n\n".join(out)


def b_ax_accuracy(d):
    a = d["accuracy"]
    m = a["multipliers"]
    ab = (d.get("ablation") or {}).get("multipliers", {})
    rows = [[n, acc(m[n]["before_test_acc"]), acc(m[n]["after_test_acc"]),
             _signed(m[n]["after_test_acc"] - m[n]["before_test_acc"], 2),
             acc(ab[n]["control_test_acc"]) if n in ab else "-",
             _signed(ab[n]["after_minus_control"], 2) if n in ab else "-", acc(m[n]["before_val_acc"]),
             acc(m[n]["after_val_acc"]), m[n]["epochs"]] for n in FIXED]
    return table(["Multiplier", "test before", "test after", "change (points)",
                  "control (EXACT fine-tuned, this table)", "after minus control (points)", f"before, {HO}", f"after, {HO}",
                  "epochs"], rows)


def _p(p):
    return f"{p:.1e}" if p < 1e-3 else rnd(p, 3)


def b_ax_ablation(d):
    a = d["ablation"]
    acc_ = d["accuracy"]["multipliers"]
    rows = []
    for n, e in a["multipliers"].items():
        v, c = e["vs_exact_finetuned"], e["vs_control"]
        rows.append([n, acc(acc_[n]["before_test_acc"]), acc(e["after_test_acc"]), acc(e["control_test_acc"]),
                     _signed(e["after_minus_control"], 2), num(v["predictions_differ"]), f"{v['wins']} / {v['losses']}",
                     _p(v["mcnemar_p"]), f"{c['wins']} / {c['losses']}", _p(c["mcnemar_p"])])
    out = [table(["Multiplier", "test before (Project B params)", "test after", "control (EXACT fine-tuned, this table)",
                  "after minus control (points)", "predictions differing from EXACT fine-tuned",
                  "wins / losses vs EXACT fine-tuned", "McNemar p", "wins / losses vs control", "McNemar p vs control"],
                 rows)]
    ex = acc_["EXACT"]["after_test_acc"]
    out.append(f"\nEXACT fine-tuned: {acc(ex)}. Wins / losses count the test images one network classifies correctly "
               f"and the other does not; p is the exact two-sided McNemar test on those discordant pairs (binomial, "
               f"`math.comb`). One standard error of an accuracy near 98.5% on {num(a['test_images'])} images is "
               f"{rnd(a['standard_error_points_at_98_5'], 2)} points.")
    rows = []
    for n, e in a["seed_summary"].items():
        rows.append([n, ", ".join(str(s) for s in e["seeds"]), acc(e["test_acc_mean"]),
                     f"{acc(e['test_acc_min'])} .. {acc(e['test_acc_max'])}",
                     _signed(e["after_minus_control_mean"], 2) if "after_minus_control_mean" in e else "-",
                     f"{_signed(e['after_minus_control_min'], 2)} .. {_signed(e['after_minus_control_max'], 2)}"
                     if "after_minus_control_mean" in e else "-"])
    out.append("\n" + table(["Fine-tuned over seeds", "seeds", "test accuracy, mean", "range",
                             "after minus control, mean (points)", "range"], rows))
    if a.get("seed_reduction"):
        out.append(f"\nSeeds reduced: {a['seed_reduction']}.")
    out.append(f"\nStart point: {a['start_point']}.")
    return "\n".join(out)


def _chg(x, ref):
    return _signed(100 * (x / ref - 1), 1) + "%"


def fmax_limit_line(s):
    """One generated line: what limits the approximate PEs' Fmax (seed-1 critical paths)."""
    pe = s["pe"]
    cp = lambda n: pe[n]["nodsp"]["critical_path_seed1"]
    cs = lambda n: pe[n]["nodsp"]["critical_path_seed1_summary"]
    ap = [n for n in FIXED[1:]]
    lo = min(ap, key=lambda n: cp(n)["delay_ns"])
    hi = max(ap, key=lambda n: cp(n)["delay_ns"])
    return (f"The sign-magnitude wrapper limits the approximate PEs' Fmax: the same wrapper around an exact multiply "
            f"(EXACT_SM) already drops the PE from {rnd(pe['EXACT']['nodsp']['fmax_mhz_median'], 1)} to "
            f"{rnd(pe['EXACT_SM']['nodsp']['fmax_mhz_median'], 1)} MHz, its seed-1 critical path growing from "
            f"{rnd(cp('EXACT')['delay_ns'], 2)} ns ({cs('EXACT')['carry_cells']} carry cells) to "
            f"{rnd(cp('EXACT_SM')['delay_ns'], 2)} ns ({cs('EXACT_SM')['carry_cells']}), within the approximate PEs' "
            f"range ({lo} {rnd(cp(lo)['delay_ns'], 2)} ns to {hi} {rnd(cp(hi)['delay_ns'], 2)} ns). EXACT_SM differs from "
            f"EXACT only by the wrapper, whose operand negations and product negation put carry chains in series "
            f"with the multiplier.")


def b_ax_synth(d):
    s = d["synth"]
    pe, best = s["pe"], s["pe_best_flow"]
    ex, sm, t0 = pe["EXACT"]["nodsp"]["lut4"], pe["EXACT_SM"]["nodsp"]["lut4"], pe["TRUNC0"]["nodsp"]["lut4"]
    rows = []
    for n in NAMES + ("EXACT_SM", "TRUNC0"):
        e, b, bf = pe[n]["nodsp"], pe[n]["booth"], best[n]
        rows.append([n, num(e["lut4"]), _chg(e["lut4"], ex) if n != "EXACT" else "-",
                     _chg(e["lut4"], sm) if n not in ("EXACT", "EXACT_SM") else "-",
                     _chg(e["lut4"], t0) if n in ("TRUNC4", "TRUNC6", "TRUNC8") else "-",
                     num(e["flip_flops"]), rnd(e["fmax_mhz_median"], 1), num(b["lut4"]), rnd(b["fmax_mhz_median"], 1),
                     f"{num(bf['lut4'])} ({'Booth' if bf['flow'] == 'booth' else '-nodsp'})",
                     _chg(bf["lut4"], best["EXACT"]["lut4"]) if n != "EXACT" else "-"])
    out = [table(["Multiplier", "PE LUT4 -nodsp", "change vs EXACT", "change vs EXACT_SM (wrapper-matched)",
                  "change vs TRUNC0", "FF", "Fmax MHz", "LUT4 Booth flow", "Fmax MHz Booth flow", "best flow LUT4",
                  f"best flow vs EXACT's best ({num(best['EXACT']['lut4'])})"], rows)]
    out.append(f"\nEXACT_SM and TRUNC0 are exact area controls (equal to EXACT on all 65,536 pairs): the approximate "
               f"cores' sign-magnitude wrapper around an exact unsigned multiply, and TRUNC's partial-product array "
               f"with nothing dropped. Best flow: the lower LUT4 of the two flows for each design.")
    dsp = pe["EXACT"]["dsp"]
    out.append(f"\nEXACT PE with DSPs allowed: {num(dsp['lut4'])} LUT4 + {dsp['mult18x18d']} MULT18X18D, "
               f"{rnd(dsp['fmax_mhz_median'], 1)} MHz.")
    rows = []
    for n in ("EXACT", "EXACT_SM", "TRUNC4", "DRUM4"):
        c, cs = pe[n]["nodsp"]["critical_path_seed1"], pe[n]["nodsp"]["critical_path_seed1_summary"]
        rows.append([n, rnd(c["delay_ns"], 2), rnd(cs["logic_ns"], 2), rnd(cs["routing_ns"], 2), cs["logic_cells"],
                     cs["carry_cells"], rnd(pe[n]["nodsp"]["fmax_mhz_median"], 1)])
    out.append("\n" + table(["Seed-1 critical path, -nodsp", "delay ns", "logic ns", "routing ns", "logic cells",
                              "carry cells", "Fmax MHz (median)"], rows))
    out.append("\n" + fmax_limit_line(s))
    acc_ = s.get("accelerator")
    if acc_:
        cyc = _cycles(d)
        flows = {"nodsp": "-nodsp", "dsp": "DSPs", "hybrid": "hybrid"}
        order = sorted((v for v in acc_.values() if v.get("placed")),
                       key=lambda v: (("hybrid", "nodsp", "dsp").index(v["flow"]), NAMES.index(v["axm"])))
        rows = []
        for v in order:
            b = acc_.get(f"EXACT_{v['flow']}", {})
            rel = v["axm"] != "EXACT" and b.get("placed")
            rows.append([v["axm"], flows[v["flow"]], num(v["lut4"]), rnd(v["lut4"] / b["lut4"], 2) + "x" if rel else "-",
                         num(v["flip_flops"]), v["mult18x18d"], v["ebr"], rnd(v["fmax_mhz_median"], 1),
                         num(round(v["fmax_mhz_median"] * 1e6 / cyc)),
                         rnd(v["fmax_mhz_median"] / b["fmax_mhz_median"], 2) + "x" if rel else "-"])
        out.append("\n" + table(["Accelerator N_ARR = 8", "flow", "LUT4", "LUT4 vs EXACT (same flow)", "FF", "DSP",
                                  "EBR", "Fmax MHz", "inferences/s at median Fmax", "throughput vs EXACT (same flow)"],
                                 rows))
        out.append(f"\nFlows: hybrid = the PPU's multipliers on DSPs and the PE multipliers in LUTs with the Yosys Booth "
                   f"pass (`syn/ecp5_hybrid.ys`, Project 1's realistic flow); -nodsp = every multiplier in LUTs; DSPs = "
                   f"`synth_ecp5` with DSPs allowed (the PE multipliers on DSPs too). Every row: {s['accelerator_source']}. "
                   f"Inferences/s = median Fmax / {num(cyc)} cycles per MNIST inference (N_ARR = 8, the same for every "
                   f"multiplier, `results/ax_net.json`): accelerator cycles only, host im2col, pooling, repacking and "
                   f"bus transfers not included.")
    return "\n".join(out)


def _cycles(d):
    c = {v["cycles_per_inference"] for v in d["net"]["multipliers"].values()}
    assert len(c) == 1, "cycles differ between multipliers"
    return c.pop()


def b_ax_noise(d):
    """Limitations bullet: the same EXACT accelerator (N_ARR = 8, DSPs allowed) in the three projects'
    synthesis results (each from its own sources). Reads results/synth.json and results/mp_synth.json
    (Project B's and Project 1's, read only) next to Project 3's."""
    pb = R("synth.json")["sizes"]["8"]["ecp5"]
    p1 = R("mp_synth.json")["accelerator"]["NONE"]
    p3 = d["synth"]["accelerator"]["EXACT_dsp"]
    rows = [pb, p1, p3]
    luts = " / ".join(num(r["lut4"]) for r in rows)
    fm = " / ".join(rnd(r["fmax_mhz_median"], 1) for r in rows)
    lo, hi = min(r["lut4"] for r in rows), max(r["lut4"] for r in rows)
    flo, fhi = min(r["fmax_mhz_median"] for r in rows), max(r["fmax_mhz_median"] for r in rows)
    return (f"- Synthesis noise: the same EXACT accelerator (N_ARR = 8, DSPs allowed) measures {luts} LUT4 and {fm} MHz "
            f"across Projects B, 1 and 3 (each built from its own sources; spread {pct(hi / lo - 1, 1)} in LUT4 and "
            f"{pct(fhi / flo - 1, 1)} in Fmax), so differences of a few percent in LUTs or Fmax are within synthesis "
            f"noise.")


def b_ax_rc(d):
    rc = d["rc_search"]
    ent = rc["entries"]
    rows = []
    for k in rc["front"]:
        e = ent[k]
        rows.append([kcfg(k), acc(e["val_acc"]), acc(e["test_acc"]), num(e["cost_proxy"]), pct(e["cost_vs_exact"]),
                     "yes" if k in rc["rtl_points"] else ""])
    for k in rc["rtl_points"]:
        if k not in rc["front"]:
            e = ent[k]
            rows.append([kcfg(k) + " (not on front)", acc(e["val_acc"]), acc(e["test_acc"]), num(e["cost_proxy"]),
                         pct(e["cost_vs_exact"]), "yes"])
    out = [table(["k conv1/conv2/fc", f"accuracy {HO}", "test acc",
                  "cost proxy (hypothetical: a fixed-k array per layer)", "vs 8/8/8 (hypothetical)", "RTL check"], rows)]
    out.append("\n" + rc_actual_cost(d))
    return "\n".join(out)


def rc_actual_cost(d):
    """This design's actual cost: the run-time DRUM_RC PE and accelerator against EXACT."""
    s = d["synth"]
    pe, acc_ = s["pe"], s["accelerator"]
    rc, ex, b = pe["DRUM_RC"]["nodsp"], pe["EXACT"]["nodsp"], s["pe_best_flow"]["EXACT"]
    an, ah = acc_["DRUM_RC_nodsp"], acc_["DRUM_RC_hybrid"]
    en, eh = acc_["EXACT_nodsp"], acc_["EXACT_hybrid"]
    return (f"The cost proxy is hypothetical: it prices each layer as a fixed-k array. This design's actual cost: the "
            f"run-time DRUM_RC PE is {num(rc['lut4'])} LUT4, {rnd(rc['lut4'] / ex['lut4'], 2)}x EXACT's -nodsp PE "
            f"({num(ex['lut4'])}) and {rnd(rc['lut4'] / b['lut4'], 2)}x the Booth-mapped exact PE ({num(b['lut4'])}), "
            f"at every k. Accelerator N_ARR = 8: {rnd(an['lut4'] / en['lut4'], 2)}x EXACT's LUT4 and "
            f"{rnd(an['fmax_mhz_median'] / en['fmax_mhz_median'], 2)}x its throughput (-nodsp); "
            f"{rnd(ah['lut4'] / eh['lut4'], 2)}x and {rnd(ah['fmax_mhz_median'] / eh['fmax_mhz_median'], 2)}x in the "
            f"hybrid flow (same cycles, so throughput follows Fmax).")


def b_ax_verification(d):
    u, g = d["unit"], d["gemm"]
    gt, gok, gm = _gemm_tot(d)
    nt, nok = _net_tot(d)
    rcp = d["net"]["rc_points"]
    n8 = [e for e in g.values() if e["n_arr"] == 8]
    other = sorted((e for e in g.values() if e["n_arr"] != 8), key=lambda e: (NAMES.index(e["axm"]), e["n_arr"]))
    sets = (f"N_ARR = 8: {len(n8)} multipliers x {n8[0]['count']}; "
            + ", ".join(f"{e['axm']} N_ARR = {e['n_arr']}: {e['count']}" for e in other))
    directed = sum(e["directed"]["pass"] for e in g.values())
    xc = [e["xcheck"] for e in g.values() if "xcheck" in e]
    rows = [
        ["Error model", "ml/ax/cores.py tables vs an independent per-pair model, the spec's hand-worked examples",
         f"{d['errors']['self_test']['tables_checked']} tables, {d['errors']['self_test']['table_mismatches']} mismatches; "
         f"{d['errors']['self_test']['doc_examples_pass']}/{d['errors']['self_test']['doc_examples']} examples"],
        ["Unit", "pe_mul for every AXM on all 65,536 signed pairs (DRUM_RC at 4 AXK), Icarus", u["summary"]],
        ["Random GEMMs", "C vs int_ax bit for bit, PERF counters vs Project B's cycle model", f"{num(gok)}/{num(gt)} "
         f"bit-exact, {num(gm)}/{num(gt)} cycle-exact ({sets})"],
        ["Directed", "MODE read-back (AXK bits), AXK latched at START, ignored by fixed multipliers",
         f"{directed}/{len(g)} pass"],
        ["Cross-simulator", "Icarus vs Verilator, C and PERF", f"{sum(x['identical'] for x in xc)}/"
         f"{sum(x['cases'] for x in xc)} identical"],
        ["Network", "100 test images per multiplier, fine-tuned parameters, A / C / pooled per layer vs int_ax",
         f"{num(nok)}/{num(nt)} inferences bit-exact"],
        ["DRUM_RC per layer", f"the {len(rcp)} RTL points ({', '.join(kcfg(k) for k in rcp)}), AXK written per layer, "
                              f"100 images each",
         f"{sum(e['inferences_bitexact'] for e in rcp.values())}/{sum(e['images'] for e in rcp.values())} bit-exact"],
    ]
    return table(["Level", "What", "Result"], rows)


def b_ax_resume(d):
    a = d["accuracy"]["multipliers"]
    pe = d["synth"]["pe"]
    rc = d["rc_search"]
    best = _best_rc(d)
    be = rc["entries"][best]
    gt, gok, _ = _gemm_tot(d)
    nt, nok = _net_tot(d)
    ex = pe["EXACT"]["nodsp"]
    t8, d4 = pe["TRUNC8"]["nodsp"], pe["DRUM4"]["nodsp"]
    smaller = _booth_smaller(d)
    return "\n".join([
        f"1. Added 8 approximate multipliers (truncated, Mitchell logarithmic, DRUM with k = 3/4/5, and a run-time "
        f"configurable DRUM) to an INT8 systolic-array accelerator in Verilog behind one parameter; verified bit-exact "
        f"on all 65,536 operand pairs, {num(gok)} random GEMMs and {num(nok)} full MNIST inferences against a "
        f"table-driven golden model, with cycle counts unchanged.",
        f"2. Error-aware fine-tuning through each multiplier's error table (straight-through gradient): TRUNC8 "
        f"{acc(a['TRUNC8']['before_test_acc'])} -> {acc(a['TRUNC8']['after_test_acc'])} and DRUM4 "
        f"{acc(a['DRUM4']['after_test_acc'])} MNIST accuracy vs {acc(a['EXACT']['after_test_acc'])} exact (same "
        f"fine-tuning); measured the cost on ECP5 with every multiplier in LUTs: TRUNC8 "
        f"{pct(1 - t8['lut4'] / ex['lut4'])} and DRUM4 {pct(1 - d4['lut4'] / ex['lut4'])} fewer PE LUTs than the exact "
        f"multiplier, but lower Fmax estimates, and against Yosys's Booth-mapped exact multiplier only "
        f"{' and '.join(smaller) if smaller else 'none'} {'is' if len(smaller) == 1 else 'are'} smaller.",
        f"3. Searched 64 per-layer settings of the run-time DRUM unit with per-setting fine-tuning; {kcfg(best)} keeps "
        f"{acc(be['test_acc'])} test accuracy (all exact: {acc(rc['entries']['888']['test_acc'])}) at "
        f"{pct(be['cost_vs_exact'])} of the exact LUT cost proxy, confirmed bit-exact in RTL with the precision "
        f"switched per layer by a register write.",
    ])


def _s1(e):
    g = e["grid"]
    cells = [(n, p) for n in g for p in e["parts"]]
    w = min(cells, key=lambda c: g[c[0]][c[1]]["test_acc"])
    b = max(cells, key=lambda c: g[c[0]][c[1]]["test_acc"])
    big = max(abs(g[n][p]["change_points"]) for n, p in cells)
    lab = lambda c: f"{c[0]} {c[1].replace('_', ' ')}"
    return (f"DRUM3 in one place (Project B parameters, no fine-tuning), change vs EXACT {acc(e['exact_test_acc'])}: "
            f"largest drop {lab(w)} {_signed(g[w[0]][w[1]]['change_points'])} points, largest gain {lab(b)} "
            f"{_signed(g[b[0]][b[1]]['change_points'])}; DRUM3 in every layer {acc(e['all_layers_test_acc'])}. The "
            f"largest single-place change is {num(big * e['test_images'] / 100)} of {num(e['test_images'])} test "
            f"images (`docs/ax/sensitivity.png`)")


def _s2(e):
    sw = e["sweep_test_acc"]
    L = e["L_rtl"]
    pts = lambda m: ", ".join(f"{l} {acc(sw[m][str(l)])}" for l in e["sweep"])
    r = e["rtl"]
    syn = e["pe_synth_nodsp"]
    lut0 = lambda m: syn[f"{m}_L0"]["lut4"]
    lutL = lambda m: syn[f"{m}_L{L}"]["lut4"]
    pe = "; ".join(f"{m} {num(lut0(m))} -> {num(lutL(m))} LUT4, "
                   f"{rnd(syn[f'{m}_L0']['fmax_mhz_median'], 1)} -> {rnd(syn[f'{m}_L{L}']['fmax_mhz_median'], 1)} MHz"
                   for m in ("EXACT", "DRUM4") if syn.get(f"{m}_L{L}", {}).get("placed"))
    # the adder is the same in both PEs, so only EXACT's change is attributed to the LOA
    pe += (f". Only EXACT's {num(lut0('EXACT') - lutL('EXACT'))}-LUT saving is attributed to the LOA; DRUM4's "
           f"{num(lut0('DRUM4') - lutL('DRUM4'))} LUTs, with the same accumulator, include synthesis variation")
    return (f"Test accuracy by AX_LOA (low accumulator bits ORed), EXACT: {pts('EXACT')}; DRUM4: {pts('DRUM4')}. "
            f"RTL at AX_LOA = {L} (the largest within {rnd(e['near_points'], 1)} points of exact for EXACT): "
            + ", ".join(f"{m} {r[m]['gemm']['bitexact']}/{r[m]['gemm']['count']} GEMMs and "
                        f"{r[m]['net_inferences_bitexact']}/{r[m]['net_images']} inferences bit-exact" for m in r)
            + f". PE alone, -nodsp, AX_LOA = 0 -> {L}: {pe}")


def _s3(e):
    c = dict(e["configs"])
    rc = c["DRUM_RC"]
    ex = c.pop("EXACT")
    rows = "; ".join(f"{n} {acc(v['before_test_acc'])} -> {acc(v['after_test_acc'])}, PE {num(v['pe_lut4_nodsp'])} "
                     f"LUT4, cost proxy {pct(v['cost_vs_exact'])}, RTL {v['rtl_inferences_bitexact']}/{v['rtl_images']} "
                     f"bit-exact" for n, v in c.items())
    return (f"Project B's CIFAR-10 CNN, EXACT {acc(e['exact_test_acc'])} with Project B's parameters and "
            f"{acc(ex['after_test_acc'])} after the same fine-tuning (the control; PE {num(e['exact_pe_lut4_nodsp'])} "
            f"LUT4, RTL {ex['rtl_inferences_bitexact']}/{ex['rtl_images']} bit-exact); before -> after fine-tuning: {rows} (DRUM_RC k = {'/'.join(str(k) for k in rc['ks'])}, the MNIST pick "
            f"{kcfg(e['drum_rc_from_mnist_pick'])} mapped by layer role). The float training proxy agrees with the "
            f"integer model on {pct(e['proxy_prediction_agreement_exact_1000'])} of EXACT predictions (1,000 test images)")


def b_ax_stretch(d):
    rows = []
    goals = (("stretch_s1", "S1 layer sensitivity map", _s1), ("stretch_s2", "S2 approximate accumulation (LOA)", _s2),
             ("stretch_s3", "S3 CIFAR-10", _s3))
    for key, name, fn in goals:
        e = d.get(key)
        rows.append([name, "not run yet", "-"] if e is None else [name, e.get("status", "done"), fn(e)])
    return table(["Goal", "Status", "Result"], rows)


BLOCKS = {"ax_headline": b_ax_headline, "ax_errors": b_ax_errors, "ax_accuracy": b_ax_accuracy,
          "ax_ablation": b_ax_ablation, "ax_noise": b_ax_noise,
          "ax_synth": b_ax_synth, "ax_rc": b_ax_rc, "ax_verification": b_ax_verification, "ax_resume": b_ax_resume,
          "ax_stretch": b_ax_stretch}


def main():
    d = load()
    plots(d)
    print("ax-results: docs/ax/pareto.png, docs/ax/rc_search.png")


if __name__ == "__main__":
    main()
