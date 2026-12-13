"""Check the unit-test dumps in build/unit/ against Python. Exact comparison, no tolerances.

pe_mul : all 65,536 products vs a*b.
pe     : the whole per-cycle trace vs a cycle model of the 2-stage PE, plus each MAC sequence's
         final accumulator vs wrap32(acc0 + int_ref.gemm(a, b)) (INT32 wraps modulo 2^32).
ppu    : every output vs int_ref.requant (INT8 mode) or int_ref.raw_out (RAW mode), for each
         PPU_STAGES variant that was simulated.
sram   : rdata after every edge vs a model with byte-enable writes and read-first reads.
Also asserts the per-layer worst-case accumulator bound of the exported MNIST network < 2^31.
"""
import json
import os
import sys

import numpy as np

from ml import int_ref

U = "build/unit"
NPZ = "build/export/mnist_int8.npz"


def s32(x):
    x = int(x) & 0xFFFFFFFF
    return x - (1 << 32) if x >> 31 else x


def s16(x):
    x = int(x) & 0xFFFF
    return x - (1 << 16) if x >> 15 else x


def s8(x):
    x = int(x) & 0xFF
    return x - 256 if x >> 7 else x


def read_hex(path):
    with open(path) as f:
        return [line.split() for line in f if line.strip()]


def check_pe_mul():
    out = read_hex(f"{U}/pe_mul.out")
    a = np.repeat(np.arange(256), 256)
    b = np.tile(np.arange(256), 256)
    bad = sum(s16(int(o[0], 16)) != s8(x) * s8(y) for o, x, y in zip(out, a, b))
    ok = len(out) == 65536 and bad == 0
    return ok, f"pe_mul: {len(out)} pairs, {bad} mismatches"


def check_pe():
    with open(f"{U}/pe_seq.json") as f:
        meta = json.load(f)
    stim = [int(x[0], 16) for x in read_hex(f"{U}/pe_stim.hex")]
    out = read_hex(f"{U}/pe.out")
    if len(out) != meta["cycles"]:
        return False, f"pe: {len(out)} dump lines, expected {meta['cycles']}"
    # Cycle model: state after edge t from inputs during cycle t.
    acc = prod = a_r = b_r = 0
    bad_trace = 0
    trace_acc = []
    for t, w in enumerate(stim):
        shift, clr = (w >> 49) & 1, (w >> 48) & 1
        a, b, acc_in = s8(w >> 40), s8(w >> 32), s32(w)
        if clr:
            acc, prod, a_r, b_r = 0, 0, 0, 0
        else:
            acc = acc_in if shift else s32(acc + prod)
            prod = a * b
            a_r, b_r = a, b
        got = out[t]
        if (s32(int(got[0], 16)), s8(int(got[1], 16)), s8(int(got[2], 16))) != (acc, a_r, b_r):
            bad_trace += 1
        trace_acc.append(s32(int(got[0], 16)))
    # Sequence level: final accumulator = wrap32(acc0 + sum a*b), the sum from int_ref.gemm.
    bad_seq = wraps = 0
    for sq in meta["seqs"]:
        a = np.array(sq["a"], np.int64)[None, :]
        b = np.array(sq["b"], np.int64)[:, None]
        exact = sq["acc0"] + int(int_ref.gemm(a, b)[0, 0])
        if not (-(1 << 31) <= exact < (1 << 31)):
            wraps += 1
        if trace_acc[sq["end"] - 1] != s32(exact):
            bad_seq += 1
    ok = bad_trace == 0 and bad_seq == 0 and wraps > 0
    return ok, (f"pe: {len(meta['seqs'])} MAC sequences ({wraps} wrap INT32), {len(stim)} cycles; "
                f"{bad_seq} sequence and {bad_trace} trace mismatches")


def check_ppu(stages):
    path = f"{U}/ppu_s{stages}.out"
    if not os.path.exists(path):
        return False, f"ppu (PPU_STAGES={stages}): no dump"
    g = np.load(f"{U}/ppu_vectors.npz")
    raw = g["raw"] == 1
    lo = np.where(g["relu"] == 1, 0, -128)
    exp = np.zeros(len(raw), np.int64)
    exp[~raw] = int_ref.requant(g["acc"][~raw], g["b_q"][~raw], g["m"][~raw], g["sh"][~raw], lo[~raw], 127)
    exp[raw] = int_ref.raw_out(g["acc"][raw], g["b_q"][raw])
    out = [x[0] for x in read_hex(path)]
    if len(out) != len(exp):
        return False, f"ppu (PPU_STAGES={stages}): {len(out)} outputs, expected {len(exp)}"
    bad = 0
    for i, o in enumerate(out):
        if "x" in o.lower() or s32(int(o, 16)) != exp[i]:
            bad += 1
    n8, nraw = int((~raw).sum()), int(raw.sum())
    return bad == 0, f"ppu (PPU_STAGES={stages}): {n8} INT8 + {nraw} RAW vectors, {bad} mismatches"


def check_sram():
    ops = [int(x[0], 16) for x in read_hex(f"{U}/sram_ops.hex")]
    out = [x[0] for x in read_hex(f"{U}/sram.out")]
    mem = [0] * 64
    rdata = None
    bad = checked = 0
    for t, w in enumerate(ops):
        en, we, addr, wd = (w >> 44) & 1, (w >> 40) & 0xF, (w >> 32) & 0x3F, w & 0xFFFFFFFF
        if en:
            rdata = mem[addr]                         # read-first
            for i in range(4):
                if (we >> i) & 1:
                    mask = 0xFF << (8 * i)
                    mem[addr] = (mem[addr] & ~mask) | (wd & mask)
        if t >= 64 and rdata is not None:             # after the initial fill
            checked += 1
            if "x" in out[t].lower() or int(out[t], 16) != rdata:
                bad += 1
    return bad == 0 and checked > 0, f"sram: {len(ops)} operations, {checked} reads checked, {bad} mismatches"


def check_bounds():
    if not os.path.exists(NPZ):
        return False, "layer bounds: no export (run make quant)"
    msgs, ok = [], True
    for p in int_ref.layer_params(NPZ):
        bnd = int_ref.acc_bound(p)
        ok &= bnd < (1 << 31)
        msgs.append(f"{p['name']} {bnd}")
    return ok, "INT32 bound per layer (worst case |acc + b_q| < 2^31): " + ", ".join(msgs)


def main():
    which = sys.argv[1:] or ["pe_mul", "pe", "ppu", "sram", "bounds"]
    results = []
    for w in which:
        if w == "ppu":
            results += [check_ppu(2), check_ppu(3)]
        else:
            results.append({"pe_mul": check_pe_mul, "pe": check_pe, "sram": check_sram,
                            "bounds": check_bounds}[w]())
    for ok, msg in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {msg}")
    allok = all(ok for ok, _ in results)
    os.makedirs("results", exist_ok=True)
    with open("results/unit.json", "w") as f:
        json.dump({"pass": allok, "checks": [{"pass": ok, "summary": m} for ok, m in results]}, f, indent=2)
    print("unit: " + ("PASS" if allok else "FAIL"))
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
