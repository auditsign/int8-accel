"""Record one `make regress` run: Project B's regression with every extension parameter at its default.

Called by `make regress` as its last step, after a pass or a failure. Reads only what this run wrote
(files modified at or after --since):
  - results/unit.json           (scripts/check_unit.py: pe_mul, pe, ppu x2, sram, INT32 bound)
  - build/lint/*.log            (one log per Verilator lint run of `make lint`)
  - build/gemm_N<n>/regress.json (scripts/compare.py: C vs int_ref, PERF vs results/gemm_N<n>.json)
  - build/net_N8/regress.json   (host/run_network.py: layers, logits, PERF vs results/net_N8.json)
Writes:
  - one line appended to results/regress_log.jsonl (committed; append-only, never rewritten), every run
  - with --out FILE, the full record to FILE (Project 1: results/mp_regress.json); refuses to replace
    an existing FILE unless --force, so a project's recorded run is not overwritten by a later one.
The RTL parameter defaults are read from rtl/accel_top.v: the regression passes no overrides.
"""
import argparse
import glob
import json
import os
import re
import subprocess
from datetime import datetime

LOG = "results/regress_log.jsonl"
GEMM_N = (4, 8, 16)
EXT_PARAMS = ("MP_IMPL", "AXM", "AX_LOA", "EN_ZSKIP", "EN_HWIM2COL", "EN_DBUF", "DATAFLOW")


def git(*a):
    r = subprocess.run(["git", *a], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def fresh(path, since):
    return os.path.exists(path) and os.path.getmtime(path) >= since


def rtl_defaults():
    src = open("rtl/accel_top.v").read()
    out = {}
    for p in EXT_PARAMS:
        m = re.search(rf"parameter\s+{p}\s*=\s*(\d+)", src)
        if m:
            out[p] = int(m.group(1))
    return out


def unit(since):
    p = "results/unit.json"
    if not fresh(p, since):
        return {"step": "unit", "ran": False}
    u = json.load(open(p))
    return {"step": "unit", "ran": True, "pass": u["pass"], "checks": len(u["checks"]),
            "passed": sum(c["pass"] for c in u["checks"]), "detail": [c["summary"] for c in u["checks"]]}


def lint(since):
    logs = [f for f in sorted(glob.glob("build/lint/*.log")) if fresh(f, since)]
    if not logs:
        return {"step": "lint", "ran": False}
    dirty = [os.path.basename(f) for f in logs if re.search(r"%(Warning|Error)", open(f).read())]
    return {"step": "lint", "ran": True, "pass": not dirty, "runs": len(logs), "clean": len(logs) - len(dirty),
            "with_warnings": dirty}


def gemm(n, since):
    p = f"build/gemm_N{n}/regress.json"
    if not fresh(p, since):
        return {"step": f"gemm_N{n}", "ran": False}
    g = json.load(open(p))
    t = g["tests"]
    return {"step": f"gemm_N{n}", "ran": True, "pass": g["pass"], "n_arr": n, "tests": len(t),
            "bit_exact": sum(r["mismatches"] == 0 and r["result"] == "RESULT PASS" for r in t),
            "mac_count_ok": sum(bool(r["mac_ok"]) for r in t),
            "perf_identical_to_committed": sum(bool(r.get("same_as_committed")) for r in t),
            "cycles_total": sum(r["cycles"] or 0 for r in t), "committed": f"results/gemm_N{n}.json"}


def net(since):
    p = "build/net_N8/regress.json"
    if not fresh(p, since):
        return {"step": "net_N8", "ran": False}
    s = json.load(open(p))
    r = s.get("regress", {})
    return {"step": "net_N8", "ran": True, "pass": s["pass"], "n_arr": s["n_arr"], "images": s["images"],
            "layers_bitexact": s["layers_bitexact"], "logits_match": s["logits_match"],
            "predictions_match": s["predictions_match"], "cycles_per_inference": s["per_inference"]["cycles"],
            "same_layer_perf_as_committed": r.get("same_layer_perf_as_committed"),
            "same_images_as_committed": r.get("same_images_as_committed"), "committed": "results/net_N8.json"}


def counts(c):
    """Short per-step counts for the one-line log."""
    if not c["ran"]:
        return "not run"
    if c["step"] == "unit":
        return f"{c['passed']}/{c['checks']} checks"
    if c["step"] == "lint":
        return f"{c['clean']}/{c['runs']} clean"
    if c["step"].startswith("gemm"):
        return (f"{c['bit_exact']}/{c['tests']} bit-exact, {c['perf_identical_to_committed']}/{c['tests']} "
                f"PERF identical")
    return (f"{c['logits_match']}/{c['images']} logits, layers bit-exact {c['layers_bitexact']}, "
            f"{c['cycles_per_inference']} cycles, PERF identical {c['same_layer_perf_as_committed']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", type=float, required=True, help="epoch seconds at the start of the run")
    ap.add_argument("--status", choices=("PASS", "FAIL"), required=True, help="the make steps' outcome")
    ap.add_argument("--failed", default="none", help="the step that failed, or none")
    ap.add_argument("--out", default="")
    ap.add_argument("--force", type=int, default=0)
    ap.add_argument("--log", default=LOG, help="the append-only log (tests point it into build/)")
    args = ap.parse_args()
    if args.out and os.path.exists(args.out) and not args.force:     # checked before anything is written
        raise SystemExit(f"regress-record: {args.out} exists; not replaced (FORCE=1 to replace)")
    checks = [unit(args.since), lint(args.since)] + [gemm(n, args.since) for n in GEMM_N] + [net(args.since)]
    ran = [c for c in checks if c["ran"]]
    all_ran = len(ran) == len(checks)
    identical = all_ran and all(c["perf_identical_to_committed"] == c["tests"] and c["bit_exact"] == c["tests"]
                                for c in checks if c["step"].startswith("gemm")) \
        and checks[-1]["same_layer_perf_as_committed"] is True and checks[-1]["same_images_as_committed"] is True
    ok = args.status == "PASS" and all_ran and all(c["pass"] for c in checks) and identical
    # what was tested: the commit plus any uncommitted change (this run's own outputs excluded)
    own = {args.log, args.out, "results/unit.json"}
    st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], capture_output=True, text=True)
    paths = [l[3:] for l in st.stdout.splitlines() if len(l) > 3]     # "XY path": not stripped, X may be a space
    changes = [p for p in paths if p not in own]
    rec = {"commit": git("rev-parse", "HEAD"), "commit_short": git("rev-parse", "--short", "HEAD"),
           "tags_at_commit": git("tag", "--points-at", "HEAD").split(), "worktree_changes": changes,
           "date": datetime.now().astimezone().isoformat(timespec="seconds"),
           "status": "PASS" if ok else "FAIL",
           "failed_step": None if args.failed in ("", "none") else args.failed,
           "rtl_param_defaults": rtl_defaults(), "rtl_param_overrides": {},
           "identical_to_committed": identical,
           "identical_means": "GEMM C bit-exact vs ml/int_ref.py and cycles, MAC_ACTIVE, stalls equal to the "
                              "committed results/gemm_N<n>.json per test; network layers bit-exact and per-layer "
                              "cycles/MACs/stalls/bytes, predictions and bit-exact flags equal to the committed "
                              "results/net_N8.json",
           "checks": checks}
    line = {k: rec[k] for k in ("commit_short", "date", "status", "failed_step", "identical_to_committed")}
    line["dirty"] = bool(changes)
    line["counts"] = {c["step"]: counts(c) for c in checks}
    with open(args.log, "a") as f:  # append-only: earlier lines are never touched
        f.write(json.dumps(line) + "\n")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rec, f, indent=1)
    print(f"regress-record: {rec['status']} at {rec['commit_short']}"
          f"{' (uncommitted changes: ' + ', '.join(changes) + ')' if changes else ''}; identical to committed "
          f"results: {identical} -> {args.log}" + (f", {args.out}" if args.out else ""))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
