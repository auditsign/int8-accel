# Approximate multiplier cores: fixed-point specification (Project 3)

This document is the specification of every multiplier in `APPROX_PLAN.md` section 2.2. The
Python model (`ml/ax/cores.py`) and the RTL (`rtl/ax/`) are both written from it; neither is
derived from the other. Where the plan leaves a detail open, the choice made here is final and
is listed under "Choices" at the end.

Notation: `x`, `y` are unsigned 8-bit operands (0..255), `x_i` is bit i of x, `>>` is a logical
right shift (floor for non-negative values), `<<` a left shift. All arithmetic is on non-negative
integers.

## 1. Signed wrapper (every approximate multiplier)

`pe_mul` keeps Project B's interface: signed 8-bit `a`, `b` in, signed 16-bit `p` out.

1. `ma = |a|`, `mb = |b|`, each 0..128, as 8-bit unsigned values (`|-128| = 128 = 8'b1000_0000`).
2. `mag = (ma = 0 or mb = 0) ? 0 : core(ma, mb)`, the unsigned core below (16 bits). **Zero rule:**
   a zero operand always gives a zero product, whatever the core.
3. `s = sign(a) XOR sign(b)`, where `sign(v)` is the sign bit `v[7]` (so `sign(0) = 0`).
4. `p = s ? -mag : mag` in 16-bit two's complement. A magnitude of 0 gives `p = 0` (the negation
   of 0 is 0, so there is never a "-0").

Only the core approximates; steps 1 to 4 around it are exact.

**Why the zero rule.** The systolic array has no valid signal per PE: every PE adds its product
register to its accumulator on every cycle of a tile, and Project B makes the idle cycles neutral
with zero operands (cleared registers, B forced to 0 outside 0 <= k < K and in columns past a
partial tile, the zero-filled A wavefront, the FLUSH cycles). An approximate multiplier must
therefore map a zero operand to 0, or each accumulator would also collect a position- and
tile-dependent sum of `p(0, 0)` terms that no K-term GEMM describes. MITCHELL and DRUMk already
give 0 for a zero operand; the rule changes only TRUNCt, whose constant `C_t` would otherwise be
added for `x = 0` or `y = 0`. For operands 0..128 every core below
returns `mag <= 25,600 < 2^15`, so step 4 never overflows 16 signed bits (checked exhaustively by
`ml/ax/test_cores.py`). `EXACT` is not wrapped: it is Project B's `p = a * b`.

## 2. Unsigned cores (8 x 8 -> 16 bits)

### TRUNCt (t = 4, 6, 8)

The exact partial-product array keeps only the bits in result columns `c >= t`:

    P = sum over i, j in 0..7 with i + j >= t of  (x_i AND y_j) * 2^(i + j)   +   C_t

`C_t` is the constant compensation: the expected value of the dropped bits when x and y are
uniform and independent over 0..255 (every bit is 1 with probability 1/2, so every partial-product
bit with probability 1/4), rounded to the nearest integer:

    E_t = (1/4) * sum over c in 0..t-1 of (c + 1) * 2^c          (c + 1 = number of (i, j) with i + j = c, c <= 7)

| t | E_t (exact) | C_t |
| --- | --- | --- |
| 4 | 49/4 = 12.25 | 12 |
| 6 | 321/4 = 80.25 | 80 |
| 8 | 1793/4 = 448.25 | 448 |

There are no ties to round. The RTL stores `C_t` as a localparam (`mul_trunc.v`, `COMP`).
The core alone gives `TRUNCt(0, y) = C_t`; the wrapper's zero rule (section 1) makes the
multiplier's product 0 whenever an operand is 0.

### MITCHELL

Classic logarithmic multiplication with 7-bit mantissa fractions:

1. If `x = 0` or `y = 0`, `P = 0`.
2. `k1 = floor(log2 x)`, `k2 = floor(log2 y)`: positions of the leading ones (0..7).
3. Mantissa fractions, in units of 2^-7: `f1 = (x - 2^k1) << (7 - k1)`, `f2 = (y - 2^k2) << (7 - k2)`
   (each 0..127; `f/128` is exactly the plan's `x1`, `x2`, because x has only k1 bits below its
   leading one and k1 <= 7).
4. `s = f1 + f2` (0..254, 8 bits).
5. `mant = 128 + (s mod 128)` (8 bits, `{1'b1, s[6:0]}`) and `e = k1 + k2 + s[7]` (0..15).
   - `s < 128` (x1 + x2 < 1): `mant = 128 + s`, `e = k1 + k2`, i.e. 2^(k1+k2) * (1 + x1 + x2) * 128.
   - `s >= 128` (x1 + x2 >= 1): `mant = s`, `e = k1 + k2 + 1`, i.e. 2^(k1+k2+1) * (x1 + x2) * 128.
6. `P = (mant << e) >> 7`: truncation to an integer (floor).

`P` fits in 16 bits for all 8-bit operands (max `(254 << 15) >> 7 = 65,024`). MITCHELL never
overestimates: `P <= x * y`.

### DRUMk (k = 3, 4, 5)

Per operand (shown for x; y is the same):

1. `w = bit length of x` (position of the leading one + 1; `w = 0` for `x = 0`).
2. If `w <= k`: `x' = x` (the operand passes through exactly).
3. Otherwise `t = w - k` bits are dropped: `m = (x >> t) OR 1` (the k bits from the leading one
   down, with the lowest of them forced to 1: the unbiasing step) and `x' = m << t`.

Then `P = x' * y' = (m_x * m_y) << (t_x + t_y)`: a k x k exact product shifted left by the total
number of dropped bits. With `t = 0` for a pass-through operand, the formula covers both cases.
In the RTL the fixed-k cores use the k x k multiplier and the shifter (the DRUM datapath).

### DRUM_RC (k chosen at run time)

One datapath whose k is `AXK` (MODE[7:6], latched at START): `00` -> k = 8, `01` -> 5, `10` -> 4,
`11` -> 3. Each operand is conditioned by masking, then one exact 8 x 8 multiplier forms `P`:

    t   = (w > k) ? w - k : 0
    x'  = (w > k) ? ((x AND NOT (2^t - 1)) OR 2^t) : x        (clear the t low bits, set bit t)
    P   = x' * y'

`(x AND NOT (2^t - 1)) OR 2^t = ((x >> t) OR 1) << t`, so `x'` is DRUMk's conditioned operand and
`DRUM_RC` at k = 3, 4, 5 equals `DRUM3`, `DRUM4`, `DRUM5` exactly. With k = 8, `w <= 8` always
holds, so `x' = x` and the product is exact. `x' <= 255`, so the multiplier stays 8 x 8.

## 3. Hand-worked examples

Every row was worked out by hand from the steps above; `ml/ax/test_cores.py` reads this table
and checks each row against the Python model and the independent per-pair implementation.
Columns: multiplier, signed operands a and b, the result p, and the working.

<!-- BEGIN:examples -->
| core | a | b | p | working |
| --- | --- | --- | --- | --- |
| DRUM4 | -100 | 57 | -6240 | 100 = 1100100 (w 7): t = 3, m = 1100 OR 1 = 1101 = 13, x' = 104; 57 = 111001 (w 6): t = 2, m = 1110 OR 1 = 15, y' = 60; 104 * 60 = 6240; signs differ |
| DRUM3 | 7 | -128 | -1120 | 7 (w 3 <= 3) passes; 128 (w 8): t = 5, m = 100 OR 1 = 5, y' = 160; 7 * 160 = 1120; signs differ |
| DRUM5 | -128 | -31 | 4216 | 128: t = 3, m = 10000 OR 1 = 17, x' = 136; 31 (w 5) passes; 136 * 31 = 4216; signs equal |
| DRUM3 | 12 | 12 | 196 | 12 = 1100 (w 4): t = 1, m = 110 OR 1 = 111 = 7, x' = 7 << 1 = 14; 14 * 14 = 196 (exact 144) |
| DRUM4 | 15 | 0 | 0 | 0 (w 0) passes; 15 * 0 = 0 |
| TRUNC4 | 13 | 11 | 124 | x = 1101, y = 1011, exact 143; dropped bits in columns 0..3: (0,0) 1, (0,1) 2, (0,3) 8, (2,0) 4, (2,1) 8, (3,0) 8 = 31; 143 - 31 + 12 = 124 |
| TRUNC6 | -128 | -128 | 16464 | 128 * 128: one partial-product bit, x_7 y_7 in column 14 >= 6, nothing dropped; 16384 + 80 = 16464 |
| TRUNC8 | 0 | -1 | 0 | zero rule: an operand is 0, so the product is 0 (the core alone would give 0 + 448) |
| TRUNC8 | 1 | -1 | -448 | x = y = 1: one partial-product bit, column 0 < 8, dropped; 1 - 1 + 448 = 448; signs differ |
| TRUNC4 | 3 | 5 | 12 | x = 11, y = 101: partial products 1 (0,0), 4 (0,2), 2 (1,0), 8 (1,2) are all in columns < 4; 15 - 15 + 12 = 12 |
| MITCHELL | 100 | 57 | 5504 | k1 = 6, f1 = 36 << 1 = 72; k2 = 5, f2 = 25 << 2 = 100; s = 172 >= 128: mant = 172, e = 12; (172 << 12) >> 7 = 5504 |
| MITCHELL | 3 | -3 | -8 | k = 1, f = 1 << 6 = 64 each; s = 128: mant = 128, e = 3; (128 << 3) >> 7 = 8; signs differ |
| MITCHELL | 5 | 3 | 14 | k1 = 2, f1 = 1 << 5 = 32; k2 = 1, f2 = 64; s = 96 < 128: mant = 224, e = 3; 1792 >> 7 = 14 |
| MITCHELL | -128 | 0 | 0 | an operand is 0 |
| DRUM_RC k=8 | -77 | 93 | -7161 | k = 8 is exact: 77 * 93 = 7161 |
| DRUM_RC k=4 | -100 | 57 | -6240 | same as DRUM4 |
<!-- END:examples -->

## 4. Choices

- **Zero rule (zero operand gives 0).** The plan defines TRUNCt as the truncated array plus a
  constant and gives the "operand 0 gives 0" rule only to MITCHELL. Taken literally, a zero
  operand would give `+-C_t`, and the accelerator could not be bit-exact against any GEMM model,
  because the array relies on zero operands being neutral (section 1). The wrapper therefore
  forces a zero product for a zero operand, for every core (exact logic; it changes only TRUNC).
  The core definitions themselves are unchanged.
- **TRUNC compensation distribution.** "Uniform independent inputs" is taken over the unsigned
  core's own input range 0..255 (every operand bit independent with probability 1/2), not over the
  magnitudes 0..128 the signed wrapper produces.
- **Known limitation: the constants assume uniform unsigned 8-bit operands.** The wrapper feeds the
  core magnitudes of at most 128, and only when both operands are non-zero. Over signed operands
  uniform in -128..127 with both non-zero, the expected dropped value is 12.35 for TRUNC4 (C_t 12),
  80.88 for TRUNC6 (C_t 80, would round to 81) and 387.77 for TRUNC8 (C_t 448, would be 388). With
  388, TRUNC8's exhaustive magnitude bias would be +0.22 instead of +59.76 and its MED 179.98
  instead of 191.24. TRUNC8 keeps 448 as built and verified; the gap is reported, not fixed.
  Computed by `ml/ax/errors.py` (`results/ax_errors.json`, `trunc_compensation_signed`).
- **MITCHELL fixed point.** 7-bit fractions represent the mantissas exactly, the sum keeps its
  carry (`s[7]`), and the antilogarithm is `(mant << e) >> 7` (floor). No rounding step anywhere.
- **DRUM_RC structure.** Operand masking plus one exact 8 x 8 multiplier, not a k x k multiplier
  and shifters: k = 8 must be exact, which needs the 8 x 8 multiplier anyway.
