"""Phase 9: render waveforms of a small GEMM to PNG (make waves).

Runs a 2x2x2 GEMM (A = [[1,2],[3,4]], B = [[5,6],[7,8]], b_q = 0, m = 2^14, sh = 14, so the
requantised outputs equal the accumulators) on a traced Verilator build with N_ARR = 4, checks
the result against int_ref, and renders from the VCD:
  docs/wave_systolic.png  skewed A/B wavefronts in PE(0..1, 0..1), accumulation, drain into the PPU
  docs/wave_control.png   register-level sequence: DIM/MODE writes, START, BUSY, DONE, STATUS polls
The VCD is parsed here (no external VCD library); every signal is sampled once per clock cycle,
just after the rising edge (i.e. the register values during that cycle).
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from host.driver import GemmSpec, decode_c, gemm_fragment, read_words, run_script, sim_binary  # noqa: E402
from scripts.gen_gemm_tests import expected  # noqa: E402

OUT = "build/waves"
STATES = ["IDLE", "LOAD", "SETUP", "STREAM", "FLUSH", "DRAIN", "NEXT", "DONE"]
T = "TOP.accel_top."
E = T + "g_os."          # the output-stationary engine (DATAFLOW = 0) sits in generate block g_os
REGS = {0x00: "CTRL", 0x04: "STATUS", 0x08: "DIM_M", 0x0C: "DIM_N", 0x10: "DIM_K", 0x14: "A_BASE",
        0x18: "B_BASE", 0x1C: "C_BASE", 0x20: "P_BASE", 0x24: "MODE"}


def parse_vcd(path, wanted):
    """{name: [(time, value_str)]} for the wanted full names (bit-selects not supported). Vector
    values are left-extended to the declared width as VCD specifies (0, or x/z if leading)."""
    ids, scope, data, t, width = {}, [], {}, 0, {}
    with open(path) as f:
        for ln in f:
            tok = ln.split()
            if not tok:
                continue
            if tok[0] == "$scope":
                scope.append(tok[2])
            elif tok[0] == "$upscope":
                scope.pop()
            elif tok[0] == "$var":
                name = ".".join(scope + [tok[4]])
                if name in wanted:
                    ids.setdefault(tok[3], []).append(name)
                    data[name] = []
                    width[name] = int(tok[2])
            elif tok[0] == "$enddefinitions":
                break
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith("$"):
                continue
            if ln[0] == "#":
                t = int(ln[1:])
            elif ln[0] in "01xzXZ":
                for n in ids.get(ln[1:], ()):
                    data[n].append((t, ln[0]))
            elif ln[0] in "bBrR":
                val, code = ln[1:].split()
                for n in ids.get(code, ()):
                    pad = val[0] if val[0] in "xzXZ" else "0"
                    data[n].append((t, val.rjust(width[n], pad)))
    missing = set(wanted) - set(data)
    if missing:
        raise SystemExit(f"waves: signals not in VCD: {sorted(missing)}")
    return data


def sample(data, clk):
    """Per cycle: value of every signal just after each rising clock edge."""
    edges = [t for (t, v), (_, p) in zip(data[clk][1:], data[clk][:-1]) if v == "1" and p == "0"]
    out = {}
    for name, ch in data.items():
        vals, j, cur = [], 0, "x"
        for e in edges:
            while j < len(ch) and ch[j][0] <= e:
                cur = ch[j][1]
                j += 1
            vals.append(cur)
        out[name] = vals
    return out


def to_int(v, signed=False, width=None):
    if any(c in "xzXZ" for c in v):
        return None
    x = int(v, 2)
    if signed and width and x >> (width - 1):
        x -= 1 << width
    return x


def draw(rows, c0, c1, title, path, marks=()):
    """rows: [(label, values per cycle, kind)] with kind 'bit' or a formatter(value_str) -> text."""
    n = len(rows)
    fig, ax = plt.subplots(figsize=(max(12.0, 0.55 * (c1 - c0) + 3.0), 0.42 * n + 1.0))
    cyc = np.arange(c0, c1)
    for r, (label, vals, kind) in enumerate(rows):
        y = n - 1 - r
        ax.text(c0 - 0.3, y + 0.35, label, ha="right", va="center", fontsize=8, family="monospace")
        vs = vals[c0:c1]
        if kind == "bit":
            ys = [y + 0.1 + 0.5 * (v == "1") for v in vs]
            ax.step(np.append(cyc, c1), ys + [ys[-1]], where="post", color="#1f4e79", lw=1.3)
            continue
        k = 0
        while k < len(vs):
            m = k
            while m + 1 < len(vs) and vs[m + 1] == vs[k]:
                m += 1
            x0, x1 = c0 + k, c0 + m + 1
            txt = kind(vs[k])
            ax.fill([x0 + 0.08, x0 + 0.2, x1 - 0.2, x1 - 0.08, x1 - 0.2, x0 + 0.2],
                    [y + 0.35, y + 0.6, y + 0.6, y + 0.35, y + 0.1, y + 0.1],
                    color="#dbe9f6" if txt else "#f2f2f2", ec="#1f4e79", lw=0.8)
            if txt:
                ax.text((x0 + x1) / 2, y + 0.35, txt, ha="center", va="center",
                        fontsize=7 if x1 - x0 > 1 or len(txt) <= 4 else 5.5)
            k = m + 1
    for x in range(c0, c1 + 1):
        ax.axvline(x, color="#e6e6e6", lw=0.5, zorder=0)
    for x, lab in marks:
        ax.axvline(x, color="#c00000", lw=0.8, ls="--")
        ax.text(x + 0.1, n - 0.05, lab, color="#c00000", fontsize=7, va="bottom")
    ax.set_xlim(c0 - 6.5, c1 + 0.2)
    ax.set_ylim(-0.2, n + 0.3)
    ax.set_yticks([])
    ax.set_xticks(range(c0, c1 + 1, 2))
    ax.set_xlabel("clock cycle (after reset)")
    ax.set_title(title, fontsize=10)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return os.path.getsize(path)


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs("docs", exist_ok=True)
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[5, 6], [7, 8]])
    spec = GemmSpec(A=A, B=B, b_q=np.zeros(2, dtype=np.int64), m=np.full(2, 1 << 14),
                    sh=np.full(2, 14), mode=0, tag="wave")
    lines, _ = gemm_fragment(spec, 4, f"{OUT}/c.txt", f"{OUT}/perf.json")
    with open(f"{OUT}/wave.cmd", "w") as f:
        f.write("\n".join(lines + ["END"]) + "\n")
    binary = sim_binary(4, trace=True)
    res, _ = run_script(f"{OUT}/wave.cmd", binary, vcd=f"{OUT}/wave.vcd", max_cycles=10_000)
    C = decode_c(read_words(f"{OUT}/c.txt"), 2, 2, spec.mode)
    if res != "RESULT PASS" or not np.array_equal(C, expected(spec)):
        raise SystemExit(f"waves: GEMM run failed or mismatched ({res})")

    pe = lambda i, j, s: f"{E}u_arr.g_row[{i}].g_col[{j}].u_pe.{s}"
    pes = [(0, 0), (0, 1), (1, 0), (1, 1)]
    wanted = [f"{T}clk", f"{E}u_ctrl.state", f"{E}arr_shift", f"{T}u_ppu.in_valid", f"{T}u_ppu.out_valid",
              f"{T}u_ppu.out_y", f"{T}c_we", f"{T}bus_we", f"{T}bus_re", f"{T}bus_addr", f"{T}bus_wdata",
              f"{T}bus_rdata", f"{T}bus_rvalid", f"{T}irq_done", f"{T}u_regs.start", f"{T}u_regs.busy",
              f"{T}u_regs.done"] + [pe(i, j, s) for i, j in pes for s in ("a_out", "b_out", "acc")]
    s = sample(parse_vcd(f"{OUT}/wave.vcd", wanted), f"{T}clk")
    state = [to_int(v) for v in s[f"{E}u_ctrl.state"]]
    st_fmt = lambda v: STATES[to_int(v)] if to_int(v) is not None else "x"
    s8 = lambda v: "" if to_int(v, True, 8) in (None, 0) else str(to_int(v, True, 8))
    s32 = lambda v: "" if to_int(v, True, 32) is None else str(to_int(v, True, 32))
    busy = [i for i, v in enumerate(state) if v not in (None, 0)]
    b0, b1 = busy[0], busy[-1] + 1

    # --- systolic view: from START to DONE
    lanes = {k: [v[len(v) - 32 * (k + 1):len(v) - 32 * k] for v in s[f"{T}u_ppu.out_y"]] for k in (0, 1)}
    rows = [("state", s[f"{E}u_ctrl.state"], st_fmt)]
    rows += [(f"a  PE({i},{j})", s[pe(i, j, "a_out")], s8) for i, j in pes]
    rows += [(f"b  PE({i},{j})", s[pe(i, j, "b_out")], s8) for i, j in pes]
    rows += [(f"acc PE({i},{j})", s[pe(i, j, "acc")], s32) for i, j in pes]
    rows += [("drain shift", s[f"{E}arr_shift"], "bit"), ("ppu in_valid", s[f"{T}u_ppu.in_valid"], "bit"),
             ("ppu out_valid", s[f"{T}u_ppu.out_valid"], "bit"),
             ("ppu y lane0", lanes[0], s32), ("ppu y lane1", lanes[1], s32)]
    cw = s[f"{T}c_we"]
    rows.append(("C write", ["1" if to_int(v) else "0" for v in cw], "bit"))
    size1 = draw(rows, b0 - 1, b1 + 2,
                 "2x2x2 GEMM on a 4x4 array: A enters row-skewed, B column-skewed (zeros blank); "
                 "accumulators drain row by row through the PPU", "docs/wave_systolic.png")

    # --- control view: register writes before START to the STATUS read that sees DONE
    we = [v == "1" for v in s[f"{T}bus_we"]]
    addr = [to_int(v) for v in s[f"{T}bus_addr"]]
    reg_w = [i for i in range(b0) if we[i] and addr[i] is not None and addr[i] < 0x40]
    c0 = max(0, reg_w[0] - 1) if reg_w else b0 - 12
    re_ = [v == "1" for v in s[f"{T}bus_re"]]
    rv = [v == "1" for v in s[f"{T}bus_rvalid"]]
    rd = [to_int(v) for v in s[f"{T}bus_rdata"]]
    seen = [i for i in range(b1, len(rv)) if rv[i] and rd[i] is not None and rd[i] & 2]
    c1 = (seen[0] + 3) if seen else b1 + 6

    def a_fmt(v, i=[0]):
        x = to_int(v)
        return "" if x is None else (REGS.get(x, f"{x:05x}") if x < 0x40 else f"{x:05x}")
    bus_addr = [v if (we[i] or re_[i]) else "x" for i, v in enumerate(s[f"{T}bus_addr"])]
    wdata = [v if we[i] else "x" for i, v in enumerate(s[f"{T}bus_wdata"])]
    rdata = [v if rv[i] else "x" for i, v in enumerate(s[f"{T}bus_rdata"])]
    hx = lambda v: "" if to_int(v) is None else f"{to_int(v):x}"
    rows = [("bus_we", s[f"{T}bus_we"], "bit"), ("bus_re", s[f"{T}bus_re"], "bit"),
            ("bus_addr", bus_addr, a_fmt), ("bus_wdata", wdata, hx),
            ("start pulse", s[f"{T}u_regs.start"], "bit"), ("BUSY", s[f"{T}u_regs.busy"], "bit"),
            ("state", s[f"{E}u_ctrl.state"], st_fmt), ("DONE", s[f"{T}u_regs.done"], "bit"),
            ("irq_done", s[f"{T}irq_done"], "bit"), ("bus_rvalid", s[f"{T}bus_rvalid"], "bit"),
            ("bus_rdata", rdata, hx)]
    size2 = draw(rows, c0, c1, "Register-level control: DIM/BASE/MODE writes, STATUS clear, CTRL.START, "
                 "BUSY while the FSM runs, DONE seen by the STATUS poll", "docs/wave_control.png",
                 marks=[(b0, "START"), (b1, "DONE")])
    ok = size1 < 400_000 and size2 < 400_000
    print(f"waves: GEMM bit-exact; docs/wave_systolic.png {size1 // 1024} KB, docs/wave_control.png "
          f"{size2 // 1024} KB (limit 400 KB) -> {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
