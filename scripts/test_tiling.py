"""Exercise host/tiling.py: with the default 16 KiB buffers no MNIST layer needs splitting, so the
host's capacity limits are shrunk here to force splits (the hardware itself is unchanged; the
sub-GEMMs are ordinary GEMMs). Must be bit-exact.

  (a) the whole network on 4 images with A = 600, B = 800, C = 300 words: conv1 and conv2 split
      along M, the FC layer along N; every layer is compared with int_ref.
  (b) a random 40 x 60 x 300 GEMM with A = 1000, B = 1500 words: split along M and N.
Writes results/tiling_N<n>.json.
"""
import argparse
import json
import sys

import numpy as np

from host.driver import MODE_RELU, GemmSpec, run_gemms
from host.run_network import run
from host.tiling import assemble, split_gemm
from scripts.gen_gemm_tests import expected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-arr", type=int, required=True)
    args = ap.parse_args()
    n = args.n_arr
    small = dict(A=600, B=800, C=300, P=512)
    s = run(n, 4, words=small, name=f"tiling_net_N{n}")
    net_gemms = {l["name"]: l["gemms_per_image"] for l in s["layers"]}

    rng = np.random.default_rng(7)
    M, N, K = 40, 60, 300
    spec = GemmSpec(A=rng.integers(-128, 128, (M, K)), B=rng.integers(-128, 128, (K, N)),
                    b_q=rng.integers(-20000, 20000, N), m=rng.integers(1 << 14, 1 << 15, N),
                    sh=np.full(N, 22), mode=MODE_RELU, tag="tile_rand")
    subs = split_gemm(spec, dict(A=1000, B=1500, C=4096, P=512), n)
    res = run_gemms([sp for sp, _ in subs], n, name=f"tiling_rand_N{n}")
    ok_rand = all(r["ok"] for r in res)
    C = assemble(M, N, [(box, r["C"]) for (_, box), r in zip(subs, res)]) if ok_rand else None
    rand_exact = bool(ok_rand and np.array_equal(C, expected(spec)))

    split_ok = all(v > 1 for v in net_gemms.values()) and len(subs) > 2
    ok = s["pass"] and rand_exact and split_ok
    out = {"n_arr": n, "pass": ok, "net_words": small, "net_gemms_per_image": net_gemms,
           "net_pass": s["pass"], "random_gemm": {"M": M, "N": N, "K": K, "sub_gemms": len(subs),
                                                  "bitexact": rand_exact}}
    with open(f"results/tiling_N{n}.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"tiling N_ARR={n}: network split into {net_gemms} GEMMs per image "
          f"({'bit-exact' if s['pass'] else 'MISMATCH'}); random GEMM split into {len(subs)} "
          f"({'bit-exact' if rand_exact else 'MISMATCH'}) -> {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
