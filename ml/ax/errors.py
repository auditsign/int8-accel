"""Error characterisation of the approximate multipliers (APPROX_PLAN.md AX1 steps 3-4, AX-O3).

For every multiplier (and DRUM_RC at each k), with e(a, b) = T[a, b] - a * b over signed operands:
  MED         mean |e|
  MRED        mean |e| / |a b| over the pairs with a b != 0 (relative error is undefined at 0)
  NMED        MED / 16,384 (the largest |a b| of signed 8-bit operands, (-128) * (-128))
  max_abs     max |e| over the pairs with non-zero weight
  bias        signed-product bias: mean e; about 0 over all signed pairs by sign symmetry (not under
              the MNIST weighting, whose operand signs are not symmetric)
  magnitude_bias  mean (|T| - |a b|): the cores' own bias on the magnitude, which the sign symmetry
              hides in `bias`
  signed_mre  mean (|T| - |a b|) / |a b| over the pairs with a b != 0 (signed mean relative error)
  error_rate  fraction of pairs with e != 0
Two weightings:
  exhaustive  all 65,536 signed pairs equally
  mnist       the joint histogram of (activation, weight) operand pairs of every MAC that Project
              B's integer network (build/export/mnist_int8.npz, int_ref) performs on the first 1,000
              training images: per layer, A operand (im2col of the layer input) x B (weights).
              Also given per layer.
  core_unsigned  the unsigned core with the zero rule over all 8-bit pairs x, y in 0..255 (65,536 pairs; NMED
              normalised by 255 * 255): the signed views above are sign-symmetric, so their bias
              nearly cancels; this view shows each core's own bias, as the literature reports it.
trunc_compensation_signed: TRUNCt's C_t is the expected dropped value for operands uniform over
  0..255; the wrapper feeds magnitudes 0..128 and applies the core only when both are non-zero, so
  the matching constant is E[dropped | signed operands uniform, both non-zero]; recorded with the
  magnitude bias and MED such a constant would give (analysis only: the cores are unchanged).
Writes results/ax_errors.json (with the self-test record build/ax/test_cores.json) and the histogram
to build/ax/operand_hist.npz.
"""
import json
import os

import numpy as np

from ml import int_ref
from ml.ax import cores
from ml.data import mnist

NPZ = "build/export/mnist_int8.npz"
OUT = "results/ax_errors.json"
HIST = "build/ax/operand_hist.npz"
SELF_TEST = "build/ax/test_cores.json"
N_IMAGES = 1000
MAX_EXACT = 128 * 128
SIGNED = np.arange(-128, 128, dtype=np.int64)
EXACT = SIGNED[:, None] * SIGNED[None, :]


def operand_histograms(n_images=N_IMAGES):
    """Per-layer 256 x 256 counts H[a + 128, w + 128] of the MAC operand pairs."""
    imgs = mnist(True).data.numpy()[:n_images]
    params = int_ref.layer_params(NPZ)
    _, layers = int_ref.run_network(params, imgs, return_layers=True)
    hists = {}
    for p in params:
        A = layers[p["name"]]["A"]                       # [n, M, K]
        B = p["B"]                                       # [K, N]
        H = np.zeros((256, 256), dtype=np.int64)
        for k in range(B.shape[0]):
            ca = np.bincount(A[:, :, k].ravel() + 128, minlength=256)
            cw = np.bincount(B[k] + 128, minlength=256)
            H += np.outer(ca, cw)
        assert H.sum() == A.shape[0] * A.shape[1] * B.shape[0] * B.shape[1]
        hists[p["name"]] = H
    return hists


def metrics(T, W):
    """Error metrics of table T under pair weights W (any non-negative 256 x 256 array)."""
    W = np.asarray(W, dtype=np.float64)
    W = W / W.sum()
    e = (np.asarray(T, dtype=np.int64) - EXACT).astype(np.float64)
    nz = EXACT != 0
    dmag = (np.abs(np.asarray(T, dtype=np.int64)) - np.abs(EXACT)).astype(np.float64)
    med = float((W * np.abs(e)).sum())
    used = W > 0
    return {
        "med": med,
        "mred": float((W[nz] * np.abs(e[nz]) / np.abs(EXACT[nz])).sum() / W[nz].sum()),
        "nmed": med / MAX_EXACT,
        "max_abs": int(np.abs(e[used]).max()),
        "bias": float((W * e).sum()),
        "magnitude_bias": float((W * dmag).sum()),
        "signed_mre": float((W[nz] * dmag[nz] / np.abs(EXACT[nz])).sum() / W[nz].sum()),
        "error_rate": float(W[e != 0].sum()),
    }


def core_metrics(name, k):
    x = np.arange(256, dtype=np.int64)[:, None]
    y = np.arange(256, dtype=np.int64)[None, :]
    ex = x * y
    approx = np.where((x == 0) | (y == 0), 0, cores.core(name, x, y, k))     # with the wrapper's zero rule
    e = (approx - ex).astype(np.float64)
    nz = ex != 0
    med = float(np.abs(e).mean())
    return {"med": med, "mred": float((np.abs(e[nz]) / ex[nz]).mean()), "nmed": med / (255 * 255),
            "max_abs": int(np.abs(e).max()), "bias": float(e.mean()), "error_rate": float((e != 0).mean())}


def trunc_signed():
    """TRUNCt's compensation over the operands the wrapper actually feeds the core."""
    a = np.arange(-128, 128, dtype=np.int64)
    A, B = np.meshgrid(a, a, indexing="ij")
    MA, MB = np.abs(A), np.abs(B)
    nz = (MA > 0) & (MB > 0)
    res = {}
    for t in (4, 6, 8):
        kept = cores.u_trunc(MA, MB, t) - cores.trunc_comp(t)
        dropped = MA * MB - kept
        ed = float(dropped[nz].mean())
        c = int(round(ed))
        T = np.where(nz, np.sign(A) * np.sign(B) * (kept + c), 0)
        res[f"TRUNC{t}"] = {"c_t": cores.trunc_comp(t), "expected_dropped_signed_nonzero": ed, "c_signed": c,
                            "magnitude_bias_with_c_signed": float((np.abs(T) - np.abs(EXACT)).mean()),
                            "med_with_c_signed": float(np.abs(T - EXACT).mean())}
    return res


def variants():
    for n in cores.FIXED:
        yield n, n, None
    for k in cores.RC_KS:
        yield f"DRUM_RC_k{k}", "DRUM_RC", k


def main():
    hists = operand_histograms()
    total = sum(hists.values())
    os.makedirs(os.path.dirname(HIST), exist_ok=True)
    np.savez_compressed(HIST, total=total, **hists)
    uniform = np.ones((256, 256))
    out = {"definitions": {
        "e": "T[a, b] - a * b over signed 8-bit operands a (activation), b (weight)",
        "med": "mean |e|", "mred": "mean |e| / |a b| over pairs with a b != 0",
        "nmed": "MED / 16384 (max |a b|)", "max_abs": "max |e| over pairs with non-zero weight",
        "bias": "signed-product bias: mean e (about 0 over all signed pairs by sign symmetry)",
        "magnitude_bias": "mean (|T| - |a b|)",
        "signed_mre": "mean (|T| - |a b|) / |a b| over pairs with a b != 0",
        "error_rate": "fraction of pairs with e != 0",
        "trunc_compensation_signed": "TRUNCt: E[dropped bits] for signed operands uniform over -128..127 with "
                                     "both non-zero (the pairs the core sees), vs C_t (unsigned 0..255)",
        "exhaustive": "all 65,536 signed pairs, equal weight",
        "core_unsigned": "the unsigned core with the zero rule over x, y in 0..255 (65,536 pairs), NMED / (255 * 255)",
        "mnist": f"joint (activation, weight) histogram of every MAC of Project B's integer network "
                 f"(build/export/mnist_int8.npz) on the first {N_IMAGES:,} MNIST training images"},
        "operands": {
            "images": N_IMAGES,
            "macs_per_layer": {k: int(v.sum()) for k, v in hists.items()},
            "macs_total": int(total.sum()),
            "activation_zero_fraction": float(total[128, :].sum() / total.sum()),
            "activation_range": [int(SIGNED[total.sum(1) > 0].min()), int(SIGNED[total.sum(1) > 0].max())],
            "weight_range": [int(SIGNED[total.sum(0) > 0].min()), int(SIGNED[total.sum(0) > 0].max())],
            "weight_zero_fraction": float(total[:, 128].sum() / total.sum()),
        },
        "multipliers": {}}
    for label, name, k in variants():
        T = cores.table(name, k)
        out["multipliers"][label] = {
            "core": name, "k": k,
            "exhaustive": metrics(T, uniform),
            "mnist": metrics(T, total),
            "mnist_per_layer": {ln: metrics(T, h) for ln, h in hists.items()},
            "core_unsigned": core_metrics(name, k),
        }
    if name == "DRUM_RC":
        out["multipliers"]["DRUM_RC"] = {"core": "DRUM_RC", "note": "runtime k: see DRUM_RC_k8/k5/k4/k3 "
                                         "(identical tables to EXACT, DRUM5, DRUM4, DRUM3)"}
    out["trunc_compensation_signed"] = trunc_signed()
    st = json.load(open(SELF_TEST))
    out["self_test"] = {"pass": st["pass"], "tables_checked": len(st["tables"]),
                        "table_mismatches": sum(t["mismatches"] for t in st["tables"].values()),
                        "doc_examples": len(st["doc_examples"]),
                        "doc_examples_pass": sum(e["pass"] for e in st["doc_examples"]),
                        "properties": {k: v for k, v in st["properties"].items() if k != "c_t"},
                        "trunc_comp": st["properties"]["c_t"]}
    out["pass"] = bool(st["pass"] and all(n in out["multipliers"] for n in cores.NAMES))
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"ax-errors: MNIST operands from {N_IMAGES} training images, {out['operands']['macs_total']:,} MACs, "
          f"{100 * out['operands']['activation_zero_fraction']:.1f}% zero activations")
    print(f"  {'multiplier':<12} {'MED':>8} {'MRED':>8} {'NMED':>9} {'max|e|':>7} {'bias':>8} {'rate':>6}"
          f" | MNIST {'MED':>8} {'MRED':>8} {'bias':>8} {'rate':>6} | u8 bias")
    for label, m in out["multipliers"].items():
        if "exhaustive" not in m:
            continue
        x, w = m["exhaustive"], m["mnist"]
        print(f"  {label:<12} {x['med']:8.2f} {x['mred']:8.4f} {x['nmed']:9.2e} {x['max_abs']:7d} {x['bias']:8.2f} "
              f"{x['error_rate']:6.3f} |       {w['med']:8.2f} {w['mred']:8.4f} {w['bias']:8.2f} {w['error_rate']:6.3f} | "
              f"{m['core_unsigned']['bias']:8.2f}")
    for n, c in out["trunc_compensation_signed"].items():
        print(f"  {n}: C_t {c['c_t']}, E[dropped | signed, non-zero] {c['expected_dropped_signed_nonzero']:.2f} -> "
              f"{c['c_signed']}: magnitude bias {c['magnitude_bias_with_c_signed']:+.2f}, MED {c['med_with_c_signed']:.2f}")
    print(f"ax-errors: {len(out['multipliers'])} entries -> {OUT} {'PASS' if out['pass'] else 'FAIL'}")
    if not out["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
