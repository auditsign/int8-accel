"""Register-level directed test (command script with R checks), run by `make gemm`.

Checks: ID = 0x1A8C0000 | N_ARR; MODE bits 7..2 read 0 and ignore writes; DIM/BASE registers
read back their 16 bits; CTRL reads 0 (START/SOFT_RESET self-clear); STATUS.DONE is set by a
GEMM and cleared by writing 1; a GEMM with a zero dimension completes immediately; SOFT_RESET
clears DONE. Any failed R check ends the run with RESULT FAIL.
"""
import argparse
import os
import sys

from host.driver import ID_PREFIX, REGS, run_script, sim_binary


def script(n_arr):
    r = lambda name, exp: f"R {REGS[name]:05x} {exp:08x}"
    w = lambda name, val: f"W {REGS[name]:05x} {val:08x}"
    s = [r("ID", ID_PREFIX | n_arr), r("STATUS", 0), r("CTRL", 0),
         w("MODE", 0xFF), r("MODE", 0x3), w("MODE", 0xFFFFFFFC), r("MODE", 0x0),
         w("DIM_M", 0xABCD1234), r("DIM_M", 0x1234), w("DIM_N", 5), r("DIM_N", 5),
         w("DIM_K", 0), r("DIM_K", 0), w("A_BASE", 7), r("A_BASE", 7),
         w("B_BASE", 9), r("B_BASE", 9), w("C_BASE", 11), r("C_BASE", 11),
         w("P_BASE", 13), r("P_BASE", 13),
         # zero-dimension GEMM: completes at once, DONE set, BUSY clear
         w("CTRL", 1), "WAIT_DONE 100", r("STATUS", 2), r("CTRL", 0),
         w("STATUS", 2), r("STATUS", 0),
         # DONE again, then SOFT_RESET clears it
         w("CTRL", 1), "WAIT_DONE 100", r("STATUS", 2), w("CTRL", 2), r("STATUS", 0),
         r("ID", ID_PREFIX | n_arr), "END"]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-arr", type=int, required=True)
    ap.add_argument("--sim", default="verilator")
    args = ap.parse_args()
    os.makedirs("build/runs", exist_ok=True)
    path = f"build/runs/regs_N{args.n_arr}_{args.sim}.cmd"
    with open(path, "w") as f:
        f.write("\n".join(script(args.n_arr)) + "\n")
    result, _ = run_script(path, sim_binary(args.n_arr, args.sim), args.sim, max_cycles=10_000)
    ok = result == "RESULT PASS"
    print(f"register test N_ARR={args.n_arr} ({args.sim}): {result}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
