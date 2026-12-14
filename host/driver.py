"""Host driver: builds command scripts for the accelerator, runs a simulator, decodes results.

Public API (stable; the follow-on projects import it):

    run_gemm(A, B, params, mode, n_arr, sim="verilator", **kw) -> (C, perf)
        One GEMM C = post(A @ B + bias). A: int8 [M x K], B: int8 [K x N], params: dict with
        per-channel 'b_q', 'm', 'sh' (length N), mode: MODE register value (bit0 RELU,
        bit1 RAW_INT32_OUT). Returns C (int64 [M x N]: INT8 values, or INT32 in RAW mode) and
        perf: {'cycles', 'mac_active', 'stalls'} from the PERF registers plus the bytes moved
        ('bytes_a', 'bytes_b', 'bytes_p', 'bytes_c') and 'bus_words' (W writes + DUMP reads).

    run_gemms(specs, n_arr, sim="verilator", name="run", jobs=None, params=None) -> list of results
        Many GEMMs (GemmSpec), split across parallel simulator processes. Each GEMM's script
        fragment is self-contained: it loads its own A, B and P, so bytes moved are per GEMM.

Buffer layouts (docs/design_notes.md): A row-major [M x K] with ceil(K/4) words per row,
B row-major [K x N] with ceil(N/4) words per row, C row-major (INT8: ceil(N/4) words per row,
RAW: N words), P 2 words per channel (b_q, {sh, m}). Padding bytes are written as 0.
"""
import json
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REGS = dict(CTRL=0x00, STATUS=0x04, DIM_M=0x08, DIM_N=0x0C, DIM_K=0x10, A_BASE=0x14,
            B_BASE=0x18, C_BASE=0x1C, P_BASE=0x20, MODE=0x24, PERF_CYCLES=0x28,
            PERF_MAC=0x2C, PERF_STALLS=0x30, ID=0x34)
ADDR = dict(A=0x10000, B=0x20000, C=0x30000, P=0x38000)
WORDS = dict(A=4096, B=4096, C=4096, P=512)          # default buffer sizes in 32-bit words
MODE_RELU, MODE_RAW = 1, 2
ID_PREFIX = 0x1A8C0000


@dataclass
class GemmSpec:
    """One GEMM: operands, per-channel parameters, mode and buffer placement (word offsets)."""
    A: np.ndarray
    B: np.ndarray
    b_q: np.ndarray
    m: np.ndarray
    sh: np.ndarray
    mode: int = 0
    a_base: int = 0
    b_base: int = 0
    c_base: int = 0
    p_base: int = 0
    tag: str = ""
    extra: dict = field(default_factory=dict)
    prec: int = 0          # Project 1: MODE[3:2] (0 P8 = Project B, 1 P4, 2 P2, 3 reserved)
    out_prec: int = 0      # Project 1: MODE[5:4] (ReLU clamp ceiling 127 / 15 / 3)
    axk: int = 0           # Project 3: MODE[7:6], DRUM_RC's k (0 -> 8 exact, 1 -> 5, 2 -> 4, 3 -> 3)

    @property
    def dims(self):
        return self.A.shape[0], self.B.shape[1], self.A.shape[1]

    @property
    def bits(self):
        """Lane width of the operands: 8 (P8, and the reserved PREC 11, which runs P8 timing), 4, 2."""
        return {1: 4, 2: 2}.get(self.prec, 8)

    @property
    def mode_reg(self):
        return self.mode | (self.prec << 2) | (self.out_prec << 4) | (self.axk << 6)


PREC_BITS = {0: 8, 1: 4, 2: 2}


def operands(spec):
    """A and B as the byte matrices written to the buffers: Project B's INT8 operands for P8 (and
    PREC 11), lane-packed along K for P4 / P2 (ml/mp/int_mp.pack; DIM_K stays the logical K)."""
    if spec.bits == 8:
        return spec.A, spec.B
    from ml.mp import int_mp
    return (int_mp.to_int8(int_mp.pack(spec.A, spec.bits, -1)),
            int_mp.to_int8(int_mp.pack(spec.B, spec.bits, 0)))


def words_per_row(n_bytes):
    return (n_bytes + 3) // 4


def c_stride(n, mode):
    return n if mode & MODE_RAW else words_per_row(n)


def pack_rows(mat):
    """int8 matrix [R x L] -> uint32 words, each row padded with 0 to ceil(L/4) words
    (little-endian: byte j of a word is column 4q + j)."""
    mat = np.asarray(mat, dtype=np.int64)
    assert mat.min(initial=0) >= -128 and mat.max(initial=0) <= 127, "operand is not INT8"
    R, L = mat.shape
    Lp = 4 * words_per_row(L)
    buf = np.zeros((R, Lp), dtype=np.uint8)
    buf[:, :L] = (mat & 0xFF).astype(np.uint8)
    return buf.reshape(-1).view("<u4").astype(np.uint64)


def pack_params(b_q, m, sh):
    b_q, m, sh = (np.asarray(x, dtype=np.int64) for x in (b_q, m, sh))
    assert np.all((m >= 0) & (m < 1 << 16)) and np.all((sh >= 0) & (sh <= 47))
    assert np.all((b_q >= -(1 << 31)) & (b_q < (1 << 31)))
    out = np.empty(2 * len(b_q), dtype=np.uint64)
    out[0::2] = b_q & 0xFFFFFFFF
    out[1::2] = (sh << 16) | m
    return out


def check_fit(spec, words=WORDS):
    M, N, K = spec.dims
    ks = K if spec.bits == 8 else -(-K // (8 // spec.bits))       # byte steps (rows of B)
    need = dict(A=spec.a_base + M * words_per_row(ks), B=spec.b_base + ks * words_per_row(N),
                C=spec.c_base + M * c_stride(N, spec.mode), P=spec.p_base + 2 * N)
    for k, v in need.items():
        if v > words[k]:
            raise ValueError(f"GEMM {spec.tag} {M}x{N}x{K} does not fit buffer {k}: {v} > {words[k]} words")
    if min(M, N, K) < 1:
        raise ValueError("GEMM dimensions must be >= 1")


def cycle_bound(spec, n_arr):
    """Generous WAIT_DONE limit (not the cycle model): never tight enough to matter."""
    M, N, K = spec.dims
    tiles = math.ceil(M / n_arr) * math.ceil(N / n_arr)
    return 4 * (tiles * (K + 8 * n_arr + 32) + math.ceil(N / n_arr) * (2 * n_arr + 4)) + 1000


def gemm_fragment(spec, n_arr, c_file, perf_file):
    """Command-script lines for one self-contained GEMM, and its byte/word counts."""
    check_fit(spec)
    M, N, K = spec.dims
    lines, st = [f"# GEMM {spec.tag} M={M} N={N} K={K} mode={spec.mode_reg}"], {}

    def write_block(region, base, words):
        a0 = ADDR[region] + 4 * base
        lines.extend(f"W {a0 + 4 * i:05x} {int(w):08x}" for i, w in enumerate(words))
        return 4 * len(words)

    a_ops, b_ops = operands(spec)
    st["bytes_a"] = write_block("A", spec.a_base, pack_rows(a_ops))
    st["bytes_b"] = write_block("B", spec.b_base, pack_rows(b_ops))
    st["bytes_p"] = write_block("P", spec.p_base, pack_params(spec.b_q, spec.m, spec.sh))
    for reg, val in (("DIM_M", M), ("DIM_N", N), ("DIM_K", K), ("A_BASE", spec.a_base),
                     ("B_BASE", spec.b_base), ("C_BASE", spec.c_base), ("P_BASE", spec.p_base),
                     ("MODE", spec.mode_reg)):
        lines.append(f"W {REGS[reg]:05x} {val:08x}")
    lines.append(f"W {REGS['STATUS']:05x} 00000002")     # clear DONE
    lines.append(f"W {REGS['CTRL']:05x} 00000001")       # START
    lines.append(f"WAIT_DONE {cycle_bound(spec, n_arr)}")
    nwords = M * c_stride(N, spec.mode)
    lines.append(f"DUMP {ADDR['C'] + 4 * spec.c_base:05x} {nwords} {c_file}")
    lines.append(f"PERF {perf_file}")
    st["bytes_c"] = 4 * nwords
    st["bus_words"] = sum(1 for ln in lines if ln.startswith("W ")) + nwords
    return lines, st


def decode_c(words, M, N, mode):
    """Dumped C words -> int64 [M x N] (INT8 values or INT32)."""
    w = np.asarray(words, dtype=np.uint64).astype(np.uint32)
    if mode & MODE_RAW:
        return w.view(np.int32).astype(np.int64).reshape(M, N)
    by = w.view(np.uint8).reshape(M, 4 * words_per_row(N))[:, :N]
    return by.view(np.int8).astype(np.int64)


def read_words(path):
    with open(path) as f:
        txt = [ln.strip() for ln in f if ln.strip()]
    if any("x" in t.lower() or "z" in t.lower() for t in txt):
        raise ValueError(f"{path}: unknown (X/Z) bits in dump")
    return [int(t, 16) for t in txt]


# ---------------------------------------------------------------------------- simulators
def build_tag(n_arr, params=None):
    tag = f"N{n_arr}"
    for k, v in sorted((params or {}).items()):
        tag += f"_{k}{v}"
    return tag


def sim_binary(n_arr, sim="verilator", params=None, trace=False):
    """Path of the simulator for this configuration, building it through make if needed.
    Call once before starting parallel runs (make is not run concurrently)."""
    tag = build_tag(n_arr, params) + ("_trace" if trace else "")
    if sim == "verilator":
        path = os.path.join(ROOT, "build", "verilator", tag, "Vaccel_top")
        target = "verilator-bin"
        sp = " ".join(f"-G{k}={v}" for k, v in sorted((params or {}).items()))
    else:
        path = os.path.join(ROOT, "build", "icarus", tag, "tb_top.vvp")
        target = "icarus-bin"
        sp = " ".join(f"-Ptb_top.{k}={v}" for k, v in sorted((params or {}).items()))
    cmd = ["make", "--no-print-directory", "-s", "-C", ROOT, target, f"N_ARR={n_arr}",
           f"SIM_TAG={tag}", f"SIM_PARAMS={sp}", f"TRACE={1 if trace else 0}"]
    subprocess.run(cmd, check=True)
    return path


def run_script(script, binary, sim="verilator", max_cycles=None, vcd=None):
    """Run one command script on a built simulator; returns (result_line, sim_cycles)."""
    limit = str(max_cycles or 2_000_000_000)
    if sim == "verilator":
        cmd = [binary, script, limit] + ([vcd] if vcd else [])
    else:
        cmd = ["vvp", "-n", binary, f"+cmd={script}", f"+max_cycles={limit}"] + \
              ([f"+vcd={vcd}"] if vcd else [])
    env = dict(os.environ, PATH=os.path.join(ROOT, "tools", "oss-cad-suite", "bin") + ":" + os.environ["PATH"])
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=env)
    lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
    res = [ln.strip() for ln in lines if ln.startswith("RESULT ")]    # vvp adds a $finish note
    result = res[-1] if res else f"RESULT FAIL no output (exit {p.returncode}) {p.stderr[-200:]}"
    sim_cycles = next((int(ln.split("=")[1]) for ln in lines if ln.startswith("SIM cycles=")), -1)
    return result, sim_cycles


def run_gemms(specs, n_arr, sim="verilator", name="run", jobs=None, params=None):
    """Run GEMMs in parallel simulator processes. Returns one dict per spec:
    {'C', 'perf' (cycles, mac_active, stalls, bytes_*, bus_words), 'result', 'ok'}."""
    work = os.path.join("build", "runs", name)
    os.makedirs(work, exist_ok=True)
    jobs = jobs or os.cpu_count() or 4
    chunks = [list(range(i, len(specs), jobs)) for i in range(min(jobs, len(specs)))]
    stats = [None] * len(specs)
    binary = sim_binary(n_arr, sim, params)

    def run_chunk(ci):
        idxs = chunks[ci]
        lines, budget = [], 1000
        for i in idxs:
            frag, st = gemm_fragment(specs[i], n_arr, f"{work}/g{i}_C.hex", f"{work}/g{i}_perf.json")
            stats[i] = st
            lines += frag
            budget += cycle_bound(specs[i], n_arr) + 2 * len(frag) + st["bus_words"]
        lines.append("END")
        script = f"{work}/chunk{ci}.cmd"
        with open(script, "w") as f:
            f.write("\n".join(lines) + "\n")
        return run_script(script, binary, sim, max_cycles=budget)

    with ThreadPoolExecutor(max_workers=jobs) as ex:
        chunk_results = list(ex.map(run_chunk, range(len(chunks))))
    out = []
    for i, spec in enumerate(specs):
        ci = next(c for c, ids in enumerate(chunks) if i in ids)
        result = chunk_results[ci][0]
        rec = {"result": result, "ok": result.strip() == "RESULT PASS", "C": None, "perf": dict(stats[i] or {})}
        if rec["ok"]:
            M, N, _ = spec.dims
            rec["C"] = decode_c(read_words(f"{work}/g{i}_C.hex"), M, N, spec.mode)
            with open(f"{work}/g{i}_perf.json") as f:
                rec["perf"].update(json.load(f))
        out.append(rec)
    return out


def ax_params(axm, params=None):
    """Simulator parameters with Project 3's AXM (none added for EXACT, Project B's build)."""
    from ml.ax import cores
    p = dict(params or {})
    if cores.AXM_CODE[axm]:
        p["AXM"] = cores.AXM_CODE[axm]
    return p or None


def run_gemm(A, B, params, mode, n_arr, sim="verilator", prec=0, out_prec=0, axm="EXACT", axk=0, **kw):
    """Run one GEMM on the RTL. See the module docstring. Returns (C, perf).
    prec / out_prec (Project 1, MODE[3:2] / MODE[5:4]): A and B are the logical operands; for
    prec 1 (P4) and 2 (P2) they are lane-packed here. The simulator needs MP_IMPL != 0 for
    prec != 0 (pass sim_params={"MP_IMPL": 1 or 2}).
    axm / axk (Project 3): the PE multiplier the simulator is built with (ml/ax/cores.NAMES; adds
    AXM to sim_params) and MODE[7:6] (DRUM_RC's k setting; ignored by every other AXM)."""
    N = np.asarray(B).shape[1]
    spec = GemmSpec(A=np.asarray(A), B=np.asarray(B), b_q=np.asarray(params["b_q"])[:N],
                    m=np.asarray(params["m"])[:N], sh=np.asarray(params["sh"])[:N], mode=mode,
                    prec=prec, out_prec=out_prec, axk=axk,
                    **{k: v for k, v in kw.items() if k in ("a_base", "b_base", "c_base", "p_base", "tag")})
    rec = run_gemms([spec], n_arr, sim=sim, name=kw.get("name", "single"), jobs=1,
                    params=ax_params(axm, kw.get("sim_params")))[0]
    if not rec["ok"]:
        raise RuntimeError(f"simulation failed: {rec['result']}")
    return rec["C"], rec["perf"]
