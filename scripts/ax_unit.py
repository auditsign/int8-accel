"""Project 3 unit tests (APPROX_PLAN.md AX2, AX-O2): `make ax-unit`.

1. Exhaustive multiplier test (Icarus): for every AXM (EXACT and the 8 approximate multipliers)
   and, for DRUM_RC, every AXK setting (k = 8, 5, 4, 3), tb/unit/tb_pe_mul_ax.sv drives pe_mul with
   all 65,536 signed operand pairs and compares each product with the table exported from
   ml/ax/cores.py (build/ax/tables/<variant>.hex). 12 runs, 0 mismatches required.
2. Lint (Verilator -Wall): pe_mul alone at every AXM; accel_top at N_ARR = 8 at every AXM, at
   N_ARR = 4 and 16 for DRUM4 and DRUM_RC, and DRUM_RC with EN_DBUF = 1 and EN_HWIM2COL = 1; the
   synthesis wrappers (syn/pe_wrap.v, syn/accel_wrap.v) at every AXM; Project B's stretch
   configurations (S1, S2, S4) at AXM = 0, which make regress does not lint.
3. Negative lint: the elaboration guards must stop AXM = 9, AXM != 0 with MP_IMPL != 0 and AXM != 0
   with DATAFLOW != 0 (the log must name the guard).
Writes results/ax_unit.json; exit 1 on any failure.
"""
import glob
import json
import os
import re
import subprocess
import sys

from ml.ax import cores

OUT = "results/ax_unit.json"
TAB = "build/ax/tables"
UB = "build/unit/ax"
LINT = "build/lint/ax"
RTL = sorted(glob.glob("rtl/*.v") + glob.glob("rtl/mp/*.v") + glob.glob("rtl/ax/*.v"))
AXRTL = ["rtl/pe_mul.v"] + sorted(glob.glob("rtl/ax/*.v"))


def run(cmd, log):
    with open(log, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode


def variants():
    for name in cores.FIXED:
        yield name, cores.AXM_CODE[name], 0, name
    for k in cores.RC_KS:
        yield "DRUM_RC", cores.AXM_CODE["DRUM_RC"], cores.K_AXK[k], f"DRUM_RC_k{k}"
    for name in cores.CONTROLS:                       # exact area controls: checked against EXACT's table
        yield name, cores.AXM_CODE[name], 0, name


def exhaustive():
    res = {}
    for name, code, axk, label in variants():
        tab = f"{TAB}/{label}.hex"
        ref = cores.table("EXACT") if name in cores.CONTROLS else cores.table_for(name, axk)
        with open(tab, "w") as f:
            f.write("\n".join(cores.to_hex_lines(ref)) + "\n")
        vvp = f"{UB}/tb_{label}.vvp"
        log = f"{UB}/tb_{label}.log"
        rc = run(["iverilog", "-g2012", "-Wall", "-Wno-timescale", "-Irtl",
                  f"-Ptb_pe_mul_ax.AXM={code}", f"-Ptb_pe_mul_ax.AXK={axk}", f'-Ptb_pe_mul_ax.TABLE="{tab}"',
                  "-o", vvp, "tb/unit/tb_pe_mul_ax.sv", *AXRTL], f"{UB}/build_{label}.log")
        if rc == 0:
            rc = run(["vvp", "-n", vvp], log)
        txt = open(log).read() if os.path.exists(log) else ""
        m = re.search(r"pairs=(\d+) mismatches=(\d+)", txt)
        warn = [ln for ln in open(f"{UB}/build_{label}.log") if "warning" in ln.lower()]
        res[label] = {"axm": name, "axm_code": code, "axk": axk, "k": cores.AXK_K[axk] if name == "DRUM_RC" else None,
                      "pairs": int(m.group(1)) if m else 0, "mismatches": int(m.group(2)) if m else None,
                      "icarus_warnings": len(warn),
                      "pass": bool(m and int(m.group(1)) == 65536 and int(m.group(2)) == 0 and not warn)}
    return res


def lint_runs():
    runs = [(f"pe_mul_AXM{c}", ["-Irtl", *AXRTL, "--top-module", "pe_mul", f"-GAXM={c}"]) for c in range(11)]
    runs += [(f"accel_top_N8_AXM{c}", ["-Irtl", *RTL, "--top-module", "accel_top", "-GN_ARR=8", f"-GAXM={c}"])
             for c in range(9)]
    for n in (4, 16):
        for c in (cores.AXM_CODE["DRUM4"], cores.AXM_CODE["DRUM_RC"]):
            runs.append((f"accel_top_N{n}_AXM{c}", ["-Irtl", *RTL, "--top-module", "accel_top", f"-GN_ARR={n}", f"-GAXM={c}"]))
    rc = cores.AXM_CODE["DRUM_RC"]
    runs.append(("accel_top_N8_AXM8_dbuf_hwim2col", ["-Irtl", *RTL, "--top-module", "accel_top", "-GN_ARR=8",
                                                     f"-GAXM={rc}", "-GEN_DBUF=1", "-GEN_HWIM2COL=1"]))
    # Project B's stretch configurations at AXM = 0 (make regress does not lint them; the stretch
    # targets lint them before their runs): S1, S2 (with and without S1), S4
    for n in (4, 8, 16):
        top = ["-Irtl", *RTL, "--top-module", "accel_top", f"-GN_ARR={n}"]
        runs.append((f"pb_s1_N{n}", top + ["-GEN_HWIM2COL=1"]))
        runs += [(f"pb_s2_N{n}_H{h}", top + ["-GEN_DBUF=1", f"-GEN_HWIM2COL={h}"]) for h in (0, 1)]
        runs.append((f"pb_s4_N{n}", top + ["-GDATAFLOW=1"]))
    for c in range(11):                               # 9, 10: the area controls (PE only)
        runs.append((f"pe_wrap_AXM{c}", ["-Irtl", *RTL, "syn/pe_wrap.v", "--top-module", "pe_wrap", f"-GAXM={c}"]))
    for c in range(9):
        runs.append((f"accel_wrap_N8_AXM{c}", ["-Irtl", *RTL, "syn/accel_wrap.v", "--top-module", "accel_wrap",
                                               "-GN_ARR=8", f"-GAXM={c}"]))
    res = {}
    for name, args in runs:
        log = f"{LINT}/{name}.log"
        code = run(["verilator", "--lint-only", "-Wall", *args], log)
        dirty = bool(re.search(r"%(Warning|Error)", open(log).read()))
        res[name] = {"pass": code == 0 and not dirty}
    return res


def negative_lints():
    cases = {
        "AXM9": (["-GAXM=9"], "unsupported_AXM_must_be_0_to_8"),
        "AXM6_MP_IMPL1": (["-GAXM=6", "-GMP_IMPL=1"], "approximate_multipliers_need_MP_IMPL_0"),
        "AXM6_DATAFLOW1": (["-GAXM=6", "-GDATAFLOW=1"], "approximate_multipliers_need_DATAFLOW_0"),
    }
    res = {}
    for name, (params, guard) in cases.items():
        log = f"{LINT}/neg_{name}.log"
        code = run(["verilator", "--lint-only", "-Wall", "-Irtl", *RTL, "--top-module", "accel_top", "-GN_ARR=8",
                    *params], log)
        stopped = code != 0 and guard in open(log).read()
        res[name] = {"guard": guard, "elaboration_stopped": bool(stopped), "pass": bool(stopped)}
    return res


def main():
    for d in (TAB, UB, LINT):
        os.makedirs(d, exist_ok=True)
    ex = exhaustive()
    li = lint_runs()
    ng = negative_lints()
    ok = all(v["pass"] for v in ex.values()) and all(v["pass"] for v in li.values()) and \
        all(v["pass"] for v in ng.values())
    out = {"exhaustive": ex, "lint": li, "negative_lint": ng, "pass": bool(ok),
           "summary": f"{sum(v['pass'] for v in ex.values())}/{len(ex)} exhaustive runs with 0 mismatches "
                      f"(65,536 pairs each), {sum(v['pass'] for v in li.values())}/{len(li)} lint runs clean, "
                      f"{sum(v['pass'] for v in ng.values())}/{len(ng)} guards stop elaboration"}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    for label, v in ex.items():
        if not v["pass"]:
            print(f"  FAIL exhaustive {label}: mismatches {v['mismatches']}, warnings {v['icarus_warnings']} "
                  f"(see {UB}/tb_{label}.log)")
    for name, v in li.items():
        if not v["pass"]:
            print(f"  FAIL lint {name} (see {LINT}/{name}.log)")
    for name, v in ng.items():
        if not v["pass"]:
            print(f"  FAIL guard {name}: elaboration not stopped by {v['guard']}")
    print(f"ax-unit: {out['summary']} -> {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
