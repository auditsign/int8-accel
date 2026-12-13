"""Generate the stimulus files for the Icarus unit testbenches (tb/unit/*.sv) into build/unit/.

pe_stim.hex   per-cycle PE stimulus, 64-bit words: [49]=shift [48]=clr [47:40]=a [39:32]=b [31:0]=acc_in
pe_seq.json   sequence bookkeeping for the checker (end cycle, a/b lists, initial value)
ppu_*.hex     PPU groups of 4 lanes: acc, b_q, {sh, m} word per lane; mode per group (bit0 relu, bit1 raw)
sram_ops.hex  SRAM operations, 64-bit words: [44]=en [43:40]=we [39:32]=addr [31:0]=wdata
"""
import json
import os

import numpy as np

from ml.test_requant import gen_vectors

OUT = "build/unit"
SEED = 2026
PE_SEQS = 10_000
PPU_LANES = 4
RAW_VECTORS = 20_000
SRAM_DEPTH = 64
SRAM_OPS = 20_000


def u32(x):
    return int(x) & 0xFFFFFFFF


def write_hex(path, words, width):
    with open(path, "w") as f:
        for w in words:
            f.write(f"{int(w):0{width}x}\n")


def gen_pe(rng):
    words, seqs = [], []
    for s in range(PE_SEQS):
        kind = rng.integers(0, 4)
        if kind == 0:   # clear, then MACs
            words.append(1 << 48)
            acc0 = 0
        else:           # preload through the drain path (shift), sometimes near the wrap point
            if kind == 1:
                acc0 = int(rng.integers(-(1 << 31), 1 << 31))
            elif kind == 2:
                acc0 = int(rng.integers((1 << 31) - 200_000, 1 << 31))      # positive wrap likely
            else:
                acc0 = int(rng.integers(-(1 << 31), -(1 << 31) + 200_000))  # negative wrap likely
            words.append((1 << 49) | u32(acc0))
        L = int(rng.integers(1, 41))
        if rng.random() < 0.2:   # extremes only
            a = rng.choice([-128, -127, -1, 0, 1, 127], L)
            b = rng.choice([-128, -127, -1, 0, 1, 127], L)
        else:
            a = rng.integers(-128, 128, L)
            b = rng.integers(-128, 128, L)
        for i in range(L):
            words.append(((int(a[i]) & 0xFF) << 40) | ((int(b[i]) & 0xFF) << 32))
        words += [0, 0]   # two idle cycles: the last pair reaches acc two cycles later
        seqs.append({"end": len(words), "acc0": acc0, "a": a.tolist(), "b": b.tolist()})
    write_hex(f"{OUT}/pe_stim.hex", words, 16)
    with open(f"{OUT}/pe_seq.json", "w") as f:
        json.dump({"cycles": len(words), "seqs": seqs}, f)
    return len(words)


def gen_ppu(rng):
    v = gen_vectors()
    n8 = len(v["acc"])
    # RAW mode: acc + b_q must fit INT32 (the legal domain of int_ref.raw_out).
    I32 = 1 << 31
    s = rng.integers(-I32, I32, RAW_VECTORS)
    s[:6] = [I32 - 1, -I32, 0, -1, 1, I32 - 2]
    acc = rng.integers(-I32, I32, RAW_VECTORS)
    bq = s - acc
    bad = (bq < -I32) | (bq >= I32)
    acc[bad] = s[bad] // 2
    bq[bad] = s[bad] - s[bad] // 2
    vec = {
        "acc": np.concatenate([v["acc"], acc]), "b_q": np.concatenate([v["b_q"], bq]),
        "m": np.concatenate([v["m"], rng.integers(0, 1 << 16, RAW_VECTORS)]),
        "sh": np.concatenate([v["sh"], rng.integers(0, 48, RAW_VECTORS)]),
        "relu": np.concatenate([v["relu"], rng.integers(0, 2, RAW_VECTORS)]),
        "raw": np.concatenate([np.zeros(n8, np.int64), np.ones(RAW_VECTORS, np.int64)]),
    }
    # Group by mode (relu, raw) into rows of PPU_LANES; pad the last row of each mode.
    order = []
    for mode in range(4):
        idx = np.nonzero(vec["relu"] + 2 * vec["raw"] == mode)[0].tolist()
        while len(idx) % PPU_LANES:
            idx.append(idx[0])
        order += idx
    order = np.array(order)
    g = {k: a[order] for k, a in vec.items()}
    write_hex(f"{OUT}/ppu_acc.hex", [u32(x) for x in g["acc"]], 8)
    write_hex(f"{OUT}/ppu_bq.hex", [u32(x) for x in g["b_q"]], 8)
    write_hex(f"{OUT}/ppu_msh.hex", [(int(sh) << 16) | int(m) for m, sh in zip(g["m"], g["sh"])], 8)
    write_hex(f"{OUT}/ppu_mode.hex", [int(g["relu"][i]) | (int(g["raw"][i]) << 1)
                                      for i in range(0, len(order), PPU_LANES)], 1)
    np.savez(f"{OUT}/ppu_vectors.npz", **g)
    return len(order) // PPU_LANES, n8, RAW_VECTORS


def gen_sram(rng):
    words = []
    for a in range(SRAM_DEPTH):          # fill every word first, so no read sees an unwritten byte
        words.append((1 << 44) | (0xF << 40) | (a << 32) | int(rng.integers(0, 1 << 32)))
    for _ in range(SRAM_OPS):
        en = int(rng.random() < 0.8)
        we = int(rng.integers(0, 16)) if rng.random() < 0.6 else 0
        words.append((en << 44) | (we << 40) | (int(rng.integers(0, SRAM_DEPTH)) << 32)
                     | int(rng.integers(0, 1 << 32)))
    write_hex(f"{OUT}/sram_ops.hex", words, 16)
    return len(words)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    pe_cycles = gen_pe(rng)
    groups, n8, nraw = gen_ppu(rng)
    sram_n = gen_sram(rng)
    with open(f"{OUT}/sizes.vh", "w") as f:
        f.write(f"`define PE_CYCLES {pe_cycles}\n`define PPU_GROUPS {groups}\n`define SRAM_OPS {sram_n}\n")
    print(f"unit vectors: PE {PE_SEQS} sequences ({pe_cycles} cycles), PPU {n8} INT8 + {nraw} RAW "
          f"vectors ({groups} rows of {PPU_LANES}), SRAM {sram_n} ops")


if __name__ == "__main__":
    main()
