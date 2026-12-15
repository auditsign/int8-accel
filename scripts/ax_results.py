"""Project 3 plots and generated document blocks (APPROX_PLAN.md AX7; `make ax-results`).

Plots: docs/ax/pareto.png (best-flow PE LUT4, MNIST test accuracy against PE LUT4, -nodsp, one point per multiplier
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
    best = d["synth"]["pe_best_flow"]
    ctrl = d["ablation"]["multipliers"]
    sm = best["EXACT_SM"]["lut4"]
    ax.axvline(sm, color="#999", ls=":", lw=1)
    ax.annotate(f"EXACT_SM {sm}: the wrapper\naround an exact multiply", (sm, 97.3), textcoords="offset points",
                xytext=(4, 0), fontsize=7, color="#666")
    for n in FIXED:
        x = best[n]["lut4"]
        if n in ctrl:
            ax.scatter([x], [ctrl[n]["control_test_acc"]], s=34, marker="x", color=cols[n], zorder=4)
        b, a = accd[n]["before_test_acc"], accd[n]["after_test_acc"]
        ax.scatter([x], [b], s=30, facecolors="none", edgecolors=cols[n], zorder=3)
        ax.scatter([x], [a], s=34, color=cols[n], zorder=4, label=n)
        if abs(a - b) > 1e-9:
            ax.annotate("", (x, a), (x, b), arrowprops=dict(arrowstyle="->", color=cols[n], lw=1.1), zorder=2)
        off = {"DRUM5": (5, -11), "EXACT": (5, 3)}.get(n, (5, 3))     # DRUM5 sits next to TRUNC4
        ax.annotate(n, (x, a), textcoords="offset points", xytext=off, fontsize=7.5, color=cols[n])
    ax.set_xlabel("PE LUT4 on ECP5, lower of the -nodsp and Booth flows (EXACT: Booth-mapped)", fontsize=9)
    ax.set_ylabel("MNIST test accuracy, integer model (%)")
    ax.set_title("Before (open) and after (filled) error-aware fine-tuning; x = control (EXACT fine-tuned, "
                 "this table)", fontsize=9.5)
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


def _regress_runs(d):
    """make regress runs since Project 3 began (results/regress_log.jsonl): those dated on or after the
    commit time of the parent of 'ax phase 0' (the AX0 pre-commit run is the first)."""
    import subprocess
    from datetime import datetime
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    ax0 = git("log", "--format=%H", "--grep=^ax phase 0:")
    start = datetime.fromisoformat(git("log", "-1", "--format=%cI", f"{ax0}^"))
    runs = [json.loads(ln) for ln in open(os.path.join(ROOT, "results", "regress_log.jsonl")) if ln.strip()]
    runs = [r for r in runs if datetime.fromisoformat(r["date"]) >= start]
    ok = [r for r in runs if r["status"] == "PASS" and r.get("identical_to_committed")]
    return len(ok), len(runs)


def _smaller_than_best_exact(d):
    best = d["synth"]["pe_best_flow"]
    return [n for n in NAMES[1:] if best[n]["lut4"] < best["EXACT"]["lut4"]]


def b_ax_headline(d):
    a, s, ab = d["accuracy"]["multipliers"], d["synth"], d["ablation"]
    pe, best, accel = s["pe"], s["pe_best_flow"], s["accelerator"]
    rc = d["rc_search"]
    ent = rc["entries"]
    ex8 = ent["888"]
    gt, gok, _ = _gemm_tot(d)
    nt, nok = _net_tot(d)
    rcp = d["net"]["rc_points"]
    rct, rok = sum(e["images"] for e in rcp.values()), sum(e["inferences_bitexact"] for e in rcp.values())
    eb = best["EXACT"]
    smaller = _smaller_than_best_exact(d)
    larger = [n for n in NAMES[1:] if n not in smaller]
    fm = [pe[n]["nodsp"]["fmax_mhz_median"] for n in NAMES[1:]] + [pe[n]["booth"]["fmax_mhz_median"] for n in NAMES[1:]]
    sm = pe["EXACT_SM"]["nodsp"]
    core = sorted(FIXED[1:], key=lambda n: pe[n]["nodsp"]["lut4"])
    lines = [
        f"- **PE area on ECP5 (one PE, nextpnr LUT4, the lower of the -nodsp and Booth flows):** against Yosys's "
        f"Booth-mapped exact PE ({num(eb['lut4'])} LUT4), only "
        + " and ".join(f"{n} ({num(best[n]['lut4'])}, {_chg(best[n]['lut4'], eb['lut4'])})" for n in smaller)
        + " are smaller; " + ", ".join(f"{n} ({num(best[n]['lut4'])})" for n in larger) + " are larger. Every "
        f"approximate PE is slower: {rnd(min(fm), 1)}-{rnd(max(fm), 1)} MHz (median of 5 seeds) against EXACT's "
        f"{rnd(pe['EXACT']['nodsp']['fmax_mhz_median'], 1)} (-nodsp) and {rnd(pe['EXACT']['booth']['fmax_mhz_median'], 1)} "
        f"MHz (Booth). Against the wrapper-matched exact control EXACT_SM ({num(sm['lut4'])} LUT4, -nodsp) the cores "
        f"save " + ", ".join(f"{n} {pct(1 - pe[n]['nodsp']['lut4'] / sm['lut4'])}" for n in core) + ".",
        f"- **The sign-magnitude wrapper sets the speed:** the same wrapper around an exact multiply (EXACT_SM) runs at "
        f"{rnd(sm['fmax_mhz_median'], 1)} MHz against EXACT's {rnd(pe['EXACT']['nodsp']['fmax_mhz_median'], 1)}; its "
        f"seed-1 critical path is {rnd(sm['critical_path_seed1']['delay_ns'], 2)} ns against "
        f"{rnd(pe['EXACT']['nodsp']['critical_path_seed1']['delay_ns'], 2)} ns.",
    ]
    eh = accel["EXACT_hybrid"]
    cyc = _cycles(d)
    hy = [n for n in NAMES[1:] if f"{n}_hybrid" in accel and accel[f"{n}_hybrid"].get("placed")]
    lines.append(
        f"- **Accelerator N_ARR = 8, realistic hybrid flow (PPU multipliers on DSPs, PE multipliers in LUTs with the "
        f"Booth pass):** EXACT {num(eh['lut4'])} LUT4 at {rnd(eh['fmax_mhz_median'], 1)} MHz "
        f"({num(round(eh['fmax_mhz_median'] * 1e6 / cyc))} inferences/s, accelerator cycles only). None of the "
        f"{len(hy)} approximate builds is smaller: " + ", ".join(f"{n} {rnd(accel[n + '_hybrid']['lut4_vs_exact_same_flow'], 2)}x LUT4 and "
                                     f"{rnd(accel[n + '_hybrid']['fmax_vs_exact_same_flow'], 2)}x throughput" for n in hy)
        + f". With every multiplier in LUTs (-nodsp), DRUM4 is {rnd(accel['DRUM4_nodsp']['lut4_vs_exact_same_flow'], 2)}x "
        f"EXACT's LUT4 at {rnd(accel['DRUM4_nodsp']['fmax_vs_exact_same_flow'], 2)}x its throughput.")
    m = ab["multipliers"]
    same = [n for n in m if m[n]["vs_exact_finetuned"]["mcnemar_p"] >= 0.05]
    below = [n for n in m if n not in same]
    lines.append(
        f"- **Accuracy after error-aware fine-tuning (integer model, 10,000 MNIST test images; EXACT fine-tuned the same "
        f"way: {acc(a['EXACT']['after_test_acc'])}):** "
        + ", ".join(f"{n} {acc(a[n]['after_test_acc'])}" for n in same)
        + f" are within noise of exact (paired McNemar p >= {rnd(min(m[n]['vs_exact_finetuned']['mcnemar_p'] for n in same), 2)}; "
        f"one standard error is about {rnd(_se(d), 2)} points, and differences under about 0.3 points are noise). "
        + "; ".join(f"{n} {acc(a[n]['after_test_acc'])} ({_signed(a[n]['after_test_acc'] - a['EXACT']['after_test_acc'], 2)} "
                    f"points, p = {_p(m[n]['vs_exact_finetuned']['mcnemar_p'])}"
                    + (f", not significant after a Bonferroni correction for the {len(m)} comparisons"
                       if m[n]['vs_exact_finetuned']['mcnemar_p'] >= 0.05 / len(m) else "") + ")" for n in below)
        + f" stay below it. EXACT itself ranges {acc(ab['seed_summary']['EXACT']['test_acc_min'])}-"
        f"{acc(ab['seed_summary']['EXACT']['test_acc_max'])} over seeds 0-2.")
    ss = ab["seed_summary"]
    gain = [n for n in m if m[n]["vs_control"]["mcnemar_p"] < 0.05]
    flat = [n for n in m if n not in gain]
    lines.append(
        f"- **Error-aware fine-tuning helps only where the multiplier is poor:** against the control (EXACT's fine-tuned "
        f"parameters under the same table, no training), "
        + "; ".join(f"{n} gains {_signed(m[n]['after_minus_control'], 2)} points (p = {_p(m[n]['vs_control']['mcnemar_p'])})"
                    + (f", {_signed(ss[n]['after_minus_control_mean'], 2)} on average over seeds 0-2 "
                       f"({_signed(ss[n]['after_minus_control_min'], 2)} to {_signed(ss[n]['after_minus_control_max'], 2)})"
                       if n in ss else "") for n in gain)
        + ". " + ", ".join(f"{n} {_signed(m[n]['after_minus_control'], 2)}" for n in flat)
        + f" (none significant"
        + (f"; DRUM3 {_signed(ss['DRUM3']['after_minus_control_mean'], 2)} on average over seeds" if "DRUM3" in ss and "DRUM3" in flat else "")
        + f"). Their before -> after gains are fine-tuning itself: EXACT gains "
        f"{_signed(a['EXACT']['after_test_acc'] - a['EXACT']['before_test_acc'], 2)} points too.")
    b3 = _best_rc(d)
    mt = _match_rc(d)
    rcpe = pe["DRUM_RC"]["nodsp"]
    lines.append(
        f"- **DRUM_RC per layer (64 settings of k for conv1/conv2/fc):** test accuracy {kcfg(b3)} {acc(ent[b3]['test_acc'])} "
        f"({_signed(ent[b3]['test_acc'] - ex8['test_acc'], 2)} points against 8/8/8's {acc(ex8['test_acc'])})"
        + (f", {kcfg(mt)} {acc(ent[mt]['test_acc'])} ({_signed(ent[mt]['test_acc'] - ex8['test_acc'], 2)}, noise)" if mt else "")
        + f". A hypothetical design with a fixed-k array per layer (the LUT cost proxy; not built) would cost "
        f"{pct(ent[b3]['cost_vs_exact'])}" + (f" and {pct(ent[mt]['cost_vs_exact'])}" if mt else "")
        + f" of all-exact. The run-time DRUM_RC PE that was built is {num(rcpe['lut4'])} LUT4 at every k: "
        f"{rnd(rcpe['lut4'] / pe['EXACT']['nodsp']['lut4'], 2)}x EXACT's -nodsp PE and "
        f"{rnd(best['DRUM_RC']['lut4'] / eb['lut4'], 2)}x the Booth-mapped exact PE.")
    pr, pt = _regress_runs(d)
    xc = d["accuracy"]["exact_crosscheck"]
    lines.append(
        f"- **Bit-exact:** all 9 multipliers and 2 exact controls exhaustively against their product tables (65,536 "
        f"pairs each, DRUM_RC at all 4 settings); {num(gok)}/{num(gt)} random GEMMs; {num(nok)}/{num(nt)} full-network "
        f"inferences (100 per multiplier) and {num(rok)}/{num(rct)} for {len(rcp)} DRUM_RC configurations with the host "
        f"writing AXK before each layer, layer by layer against `ml/ax/int_ax.py`; int_ax with the EXACT table "
        f"{'reproduces' if xc['int_ax_equals_int_ref_logits'] else 'does not reproduce'} int_ref's logits on all "
        f"{num(xc['images'])} test images; Project B's regression at AXM = EXACT passed {pr}/{pt} runs; cycle counts "
        f"equal Project B's.")
    return "\n".join(lines)


def b_ax_resume(d):
    a, ab = d["accuracy"]["multipliers"], d["ablation"]
    s = d["synth"]
    pe, best, accel = s["pe"], s["pe_best_flow"], s["accelerator"]
    gt, gok, _ = _gemm_tot(d)
    nt, nok = _net_tot(d)
    rcp = d["net"]["rc_points"]
    rok = sum(e["inferences_bitexact"] for e in rcp.values())
    smaller = _smaller_than_best_exact(d)
    m, ss = ab["multipliers"], ab["seed_summary"]
    t8 = m["TRUNC8"]
    flat = [n for n in m if m[n]["vs_control"]["mcnemar_p"] >= 0.05]
    return "\n".join([
        f"1. Added 8 approximate multipliers (truncated, Mitchell logarithmic, DRUM with k = 3/4/5, and a run-time "
        f"configurable DRUM) to an INT8 systolic-array accelerator in Verilog behind one parameter; verified bit-exact "
        f"against a table-driven golden model on all 65,536 operand pairs, {num(gok)} random GEMMs and "
        f"{num(nok + rok)} full MNIST inferences, with Project B's cycle counts unchanged.",
        f"2. Measured the hardware cost on ECP5 against exact controls: against Yosys's Booth-mapped exact PE only "
        + " and ".join(f"{n} ({_chg(best[n]['lut4'], best['EXACT']['lut4'])} LUT4)" for n in smaller)
        + f" are smaller and every approximate PE is slower (the sign-magnitude wrapper alone, around an exact multiply, "
        f"takes the -nodsp PE from "
        f"{rnd(pe['EXACT']['nodsp']['fmax_mhz_median'], 1)} to {rnd(pe['EXACT_SM']['nodsp']['fmax_mhz_median'], 1)} "
        f"MHz); in the realistic hybrid flow none of the approximate accelerators built is smaller than exact "
        f"(" + ", ".join(f"{n} {rnd(accel[n + '_hybrid']['lut4_vs_exact_same_flow'], 2)}x" for n in NAMES[1:]
                         if accel.get(n + "_hybrid", {}).get("placed")) + " LUT4).",
        f"3. Error-aware fine-tuning through each multiplier's error table, tested against an exact-fine-tuned control "
        f"with McNemar tests and 3 seeds: it lifts TRUNC8 from {acc(a['TRUNC8']['before_test_acc'])} to "
        f"{acc(a['TRUNC8']['after_test_acc'])}, which stays "
        f"{rnd(a['EXACT']['after_test_acc'] - a['TRUNC8']['after_test_acc'], 2)} points below exact fine-tuned (McNemar "
        f"p = {_p(t8['vs_exact_finetuned']['mcnemar_p'])}); its gain beyond the control is "
        f"{_signed(ss['TRUNC8']['after_minus_control_mean'], 2)} points on average over 3 seeds (McNemar "
        f"p = {_p(t8['vs_control']['mcnemar_p'])} at seed 0); for the other {len(flat)} multipliers the gain is "
        f"mostly fine-tuning itself (at seed 0 all within {rnd(max(abs(m[n]['after_minus_control']) for n in flat), 2)} "
        f"points of the control, none significant; DRUM3 {_signed(ss['DRUM3']['after_minus_control_mean'], 2)} on "
        f"average over 3 seeds).",
    ])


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
        ["Golden model", "ml/ax/int_ax.py with the EXACT table vs ml/int_ref.py, logits on the MNIST test set",
         f"{'identical' if d['accuracy']['exact_crosscheck']['int_ax_equals_int_ref_logits'] else 'DIFFERENT'} on "
         f"{num(d['accuracy']['exact_crosscheck']['images'])} images"],
        ["Unit", "pe_mul for every AXM on all 65,536 signed pairs (DRUM_RC at 4 AXK; EXACT_SM and TRUNC0 against "
                 "EXACT's table), Icarus", u["summary"]],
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
    pr, pt = _regress_runs(d)
    rows.append(["Project B regression", "every `make regress` run at AXM = EXACT since Project 3 began (before its commits): unit, lint, "
                 "50 GEMMs at N_ARR = 4, 8, 16, 20 network images, against Project B's committed results "
                 "(`results/regress_log.jsonl`)", f"{pr}/{pt} runs PASS, results and cycle counts identical"])
    return table(["Level", "What", "Result"], rows)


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


def _s3(e, best):
    """best: ax_synth.json's pe_best_flow (each PE's lower LUT4 of the -nodsp and Booth flows)."""
    c = dict(e["configs"])
    rc = c["DRUM_RC"]
    ex = c.pop("EXACT")
    rows = "; ".join(f"{n} {acc(v['before_test_acc'])} -> {acc(v['after_test_acc'])}, PE {num(v['pe_lut4_nodsp'])} "
                     + ("LUT4 -nodsp (the run-time PE that was built), hypothetical cost proxy of a fixed-k array per "
                        "layer " if n == "DRUM_RC" else "LUT4 -nodsp, LUT cost proxy against EXACT's -nodsp PE ")
                     + f"{pct(v['cost_vs_exact'])}"
                     + (f" (best flow against the Booth-mapped exact PE: {num(best[n]['lut4'])} vs "
                        f"{num(best['EXACT']['lut4'])} LUT4, {rnd(best[n]['lut4_vs_exact_best'], 2)}x)"
                        if n != "DRUM_RC" and n in best else "") +
                     f", RTL {v['rtl_inferences_bitexact']}/{v['rtl_images']} "
                     f"bit-exact" for n, v in c.items())
    return (f"Project B's CIFAR-10 CNN, EXACT {acc(e['exact_test_acc'])} with Project B's parameters and "
            f"{acc(ex['after_test_acc'])} after the same fine-tuning (the control; PE {num(e['exact_pe_lut4_nodsp'])} "
            f"LUT4, RTL {ex['rtl_inferences_bitexact']}/{ex['rtl_images']} bit-exact); before -> after fine-tuning: {rows} (DRUM_RC k = {'/'.join(str(k) for k in rc['ks'])}, the MNIST pick "
            f"{kcfg(e['drum_rc_from_mnist_pick'])} mapped by layer role). The float training proxy agrees with the "
            f"integer model on {pct(e['proxy_prediction_agreement_exact_1000'])} of EXACT predictions (1,000 test images)")


def b_ax_stretch(d):
    rows = []
    goals = (("stretch_s1", "S1 layer sensitivity map", _s1), ("stretch_s2", "S2 approximate accumulation (LOA)", _s2),
             ("stretch_s3", "S3 CIFAR-10", lambda e: _s3(e, d["synth"]["pe_best_flow"])))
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
