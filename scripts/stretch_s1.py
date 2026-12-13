"""Stretch goal S1: hardware im2col and max pooling (RTL parameter EN_HWIM2COL = 1).

One command script per image runs the whole MNIST network on the accelerator:
  conv1  ordinary GEMM (host im2col: one input channel would waste 3 of every 4 bytes in the HWC
         layout), POOL on: the 2x2 max-pooled INT8 output goes straight into the A buffer
  conv2  IM2COL on (A generated from that pooled map, weights permuted to (ky, kx, c) order),
         POOL on: pooled output into the A buffer again
  fc     IM2COL on, as a 5x5 'convolution' over the 5x5x16 map (weights permuted to HWC order),
         RAW INT32 output: the host reads back only the 10 logits
The weights and parameters of all three layers are written in every image's script (the same
per-image accounting as Phase 5). Verification-only reads (the two pooled maps, checked against
int_ref) are not counted as traffic.

Checks, per image: logits and both pooled maps bit-exact with int_ref; per-layer cycles equal to
model/cycle_model.py (S1 terms). Compares bytes moved and end-to-end cycles (accelerator cycles
+ one bus word per cycle) with the Phase 5 numbers of results/net_N<n>.json.
Writes results/stretch_s1.json.
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from host.driver import ADDR, MODE_RAW, MODE_RELU, REGS, pack_params, pack_rows, read_words, run_script, sim_binary
from host.hw_im2col import (cwords, from_hwc_words, im2col_regs, permute_conv_B, permute_fc_B, pool_regs)
from ml import int_ref
from ml.data import mnist
from model.cycle_model import gemm_perf

NPZ = "build/export/mnist_int8.npz"
S1_REGS = {"IM_CFG": 0x40, "IM_ABASE": 0x44, "IM_CW": 0x48, "IM_OW": 0x4C, "IM_ROWJ": 0x50,
           "IM_KRW": 0x54, "IM_KRJ": 0x58, "PL_DST": 0x5C, "PL_PH": 0x60, "PL_PW": 0x64,
           "PL_PSTEP": 0x68, "PL_RSTEP": 0x6C, "PL_DOWN": 0x70}
BCAST = ADDR["A"] + 0x8000          # A broadcast window (bank-local word w at BCAST + 4w)
A_WORDS = 4096
PARAMS = {"EN_HWIM2COL": 1}
SIZES = {4: 10, 8: 50, 16: 10}      # images simulated per array size


def wr(lines, addr, val):
    lines.append(f"W {addr:05x} {int(val) & 0xFFFFFFFF:08x}")


def block(lines, base_addr, words):
    for i, w in enumerate(words):
        wr(lines, base_addr + 4 * i, w)


def regs(lines, **kv):
    for k, v in kv.items():
        wr(lines, REGS[k] if k in REGS else S1_REGS[k], v)


def plan(params, n_arr):
    """Static layout and per-layer configuration (identical for every image)."""
    c1, c2, fc = params
    depth = A_WORDS // (n_arr // 4)                 # bank-local words per A bank
    d1, d2 = depth // 2, 0                          # pooled conv1 / conv2 maps (bank-local)
    B = {"conv1": np.asarray(c1["B"]), "conv2": permute_conv_B(c2), "fc": permute_fc_B(fc, 16, 5, 5)}
    bb, pb, b_base, p_base = 0, 0, {}, {}
    for p in params:                                # pack every layer's B and P one after another
        b_base[p["name"]], p_base[p["name"]] = bb, pb
        bb += B[p["name"]].shape[0] * cwords(p["cout"])
        pb += 2 * p["cout"]
    assert bb <= 4096 and pb <= 512
    L = [
        dict(name="conv1", M=676, N=8, K=9, mode=MODE_RELU, im=None,
             pool=pool_regs(8, 26, 26, d1), cfg=2),
        dict(name="conv2", M=121, N=16, K=72, mode=MODE_RELU, im=im2col_regs(8, 13, 3, 11, d1),
             pool=pool_regs(16, 11, 11, d2), cfg=3),
        dict(name="fc", M=1, N=10, K=400, mode=MODE_RAW, im=im2col_regs(16, 5, 5, 1, d2),
             pool=None, cfg=1),
    ]
    for l in L:
        assert B[l["name"]].shape[0] == l["K"]
    return L, B, b_base, p_base, d1, d2


def script(i, A1, params, layout, n_arr, out):
    L, B, b_base, p_base, d1, d2 = layout
    lines, traffic = [], 0
    for p in params:
        block(lines, ADDR["B"] + 4 * b_base[p["name"]], pack_rows(B[p["name"]]))
        block(lines, ADDR["P"] + 4 * p_base[p["name"]], pack_params(p["b_q"], p["m"], p["sh"]))
    block(lines, ADDR["A"], pack_rows(A1))
    for l in L:
        regs(lines, DIM_M=l["M"], DIM_N=l["N"], DIM_K=l["K"], A_BASE=0, B_BASE=b_base[l["name"]],
             C_BASE=0, P_BASE=p_base[l["name"]], MODE=l["mode"], IM_CFG=l["cfg"])
        if l["im"]:
            regs(lines, **l["im"])
        if l["pool"]:
            regs(lines, **l["pool"])
        regs(lines, STATUS=2, CTRL=1)
        lines.append("WAIT_DONE 2000000")
        lines.append(f"PERF {out}/perf_{l['name']}.json")
    lines.append(f"DUMP {ADDR['C']:05x} 10 {out}/logits.txt")
    traffic = sum(1 for ln in lines if ln.startswith("W ")) + 10
    # verification only (not traffic): the two pooled maps in the A broadcast window
    lines.append(f"DUMP {BCAST + 4 * d1:05x} {13 * 13 * 2} {out}/pool1.txt")
    lines.append(f"DUMP {BCAST + 4 * d2:05x} {5 * 5 * 4} {out}/pool2.txt")
    lines.append("END")
    path = f"{out}/cmd.txt"
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path, traffic


def model_layer(l, n_arr):
    pool = None
    if l["pool"]:
        pool = dict(ph=l["pool"]["PL_PH"], pw=l["pool"]["PL_PW"], cw=cwords(l["N"]))
    return gemm_perf(l["M"], l["N"], l["K"], n_arr, raw=bool(l["mode"] & MODE_RAW),
                     im2col=l["im"] is not None, pool=pool)


def run_size(n_arr, n_images):
    params = int_ref.layer_params(NPZ)
    ds = mnist(False)
    imgs = ds.data.numpy()[:n_images]
    ref_logits, ref = int_ref.run_network(params, imgs, return_layers=True)
    layout = plan(params, n_arr)
    binary = sim_binary(n_arr, params=PARAMS)
    root = f"build/s1/N{n_arr}"

    def one(i):
        out = f"{root}/img{i}"
        os.makedirs(out, exist_ok=True)
        path, traffic = script(i, ref["conv1"]["A"][i], params, layout, n_arr, out)
        res, _ = run_script(path, binary, max_cycles=50_000_000)
        r = {"index": i, "result": res, "traffic_words": traffic}
        if res != "RESULT PASS":
            return r
        w = np.asarray(read_words(f"{out}/logits.txt"), dtype=np.int64)
        logits = np.where(w >= 1 << 31, w - (1 << 32), w)
        p1 = from_hwc_words(read_words(f"{out}/pool1.txt"), 8, 13, 13)
        p2 = from_hwc_words(read_words(f"{out}/pool2.txt"), 16, 5, 5)
        r.update(logits_ok=bool(np.array_equal(logits, ref_logits[i])),
                 pool1_ok=bool(np.array_equal(p1, ref["conv1"]["out"][i])),
                 pool2_ok=bool(np.array_equal(p2, ref["conv2"]["out"][i])),
                 pred=int(logits.argmax()),
                 perf={l["name"]: json.load(open(f"{out}/perf_{l['name']}.json")) for l in layout[0]})
        return r

    with ThreadPoolExecutor(max(1, os.cpu_count() - 2)) as ex:
        runs = list(ex.map(one, range(n_images)))
    ok_runs = [r for r in runs if r["result"] == "RESULT PASS"]
    exact = all(r["result"] == "RESULT PASS" and r["logits_ok"] and r["pool1_ok"] and r["pool2_ok"] for r in runs)
    L = layout[0]
    layers, model_ok = [], True
    for l in L:
        cyc = {r["perf"][l["name"]]["cycles"] for r in ok_runs}
        m = model_layer(l, n_arr)
        same = len(cyc) == 1
        c = next(iter(cyc)) if cyc else None
        model_ok &= same and c == m["cycles"]
        layers.append({"name": l["name"], "mode": {1: "im2col", 2: "pool", 3: "im2col+pool"}[l["cfg"]],
                       "cycles": c, "model_cycles": m["cycles"], "same_all_images": same,
                       "mac_active": ok_runs[0]["perf"][l["name"]]["mac_active"] if ok_runs else None,
                       "stalls": ok_runs[0]["perf"][l["name"]]["stalls"] if ok_runs else None})
    with open(f"results/net_N{n_arr}.json") as f:
        base = json.load(f)["per_inference"]
    cycles = sum(l["cycles"] or 0 for l in layers)
    traffic = ok_runs[0]["traffic_words"] if ok_runs else None
    before = {"accel_cycles": base["cycles"], "bus_words": base["bus_words"],
              "bytes_moved": base["bytes_a"] + base["bytes_b"] + base["bytes_p"] + base["bytes_c"],
              "end_to_end_cycles": base["cycles"] + base["bus_words"]}
    after = {"accel_cycles": cycles, "bus_words": traffic,
             "end_to_end_cycles": cycles + (traffic or 0)}
    s = {"n_arr": n_arr, "images": n_images, "bitexact": exact, "model_exact": model_ok,
         "logits_match": sum(1 for r in ok_runs if r["logits_ok"]),
         "pooled_maps_match": sum(1 for r in ok_runs if r["pool1_ok"] and r["pool2_ok"]),
         "layers": layers, "before": before, "after": after,
         "bus_word_reduction": 1 - traffic / base["bus_words"] if traffic else None,
         "end_to_end_change": after["end_to_end_cycles"] / before["end_to_end_cycles"] - 1,
         "accel_cycle_change": cycles / base["cycles"] - 1}
    print(f"  N_ARR={n_arr}: {s['logits_match']}/{n_images} logits, {s['pooled_maps_match']}/{n_images} "
          f"pooled maps bit-exact; cycles model {'exact' if model_ok else 'MISMATCH'}; bus words "
          f"{base['bus_words']} -> {traffic}; accelerator cycles {base['cycles']} -> {cycles}; end-to-end "
          f"{before['end_to_end_cycles']} -> {after['end_to_end_cycles']}")
    return s


def main():
    out = {"id": "S1", "name": "hardware im2col and max pooling (EN_HWIM2COL=1)", "sizes": {}}
    for n, k in SIZES.items():
        out["sizes"][str(n)] = run_size(n, k)
    ok = all(v["bitexact"] and v["model_exact"] for v in out["sizes"].values())
    s8 = out["sizes"]["8"]
    out["status"] = "done" if ok else "failed"
    out["summary"] = (f"N_ARR=8, {s8['images']} images bit-exact (logits and pooled maps): bus words per "
                      f"inference {s8['before']['bus_words']} -> {s8['after']['bus_words']}, accelerator cycles "
                      f"{s8['before']['accel_cycles']} -> {s8['after']['accel_cycles']}, end-to-end (1 bus word/cycle) "
                      f"{s8['before']['end_to_end_cycles']} -> {s8['after']['end_to_end_cycles']}")
    out["pass"] = ok
    with open("results/stretch_s1.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"stretch S1: {'PASS' if ok else 'FAIL'} -> results/stretch_s1.json")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
