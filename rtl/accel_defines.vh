// accel_defines.vh - register map, address map and constants shared by the RTL and testbenches.
// The Python side mirrors these in host/driver.py (REGS); keep the two in step.
`ifndef ACCEL_DEFINES_VH
`define ACCEL_DEFINES_VH

// Register byte offsets (region 0x00000-0x000FF)
`define REG_CTRL         8'h00   // bit0 START (self-clearing), bit1 SOFT_RESET (self-clearing)
`define REG_STATUS       8'h04   // bit0 BUSY, bit1 DONE (write 1 to clear)
`define REG_DIM_M        8'h08
`define REG_DIM_N        8'h0C
`define REG_DIM_K        8'h10
`define REG_A_BASE       8'h14   // word offsets into each buffer
`define REG_B_BASE       8'h18
`define REG_C_BASE       8'h1C
`define REG_P_BASE       8'h20
`define REG_MODE         8'h24   // bit0 RELU, bit1 RAW_INT32_OUT, bits 7..2 reserved (read 0)
`define REG_PERF_CYCLES  8'h28
`define REG_PERF_MAC     8'h2C
`define REG_PERF_STALLS  8'h30
`define REG_ID           8'h34

`define ID_PREFIX        32'h1A8C0000

// Stretch goal S1 (EN_HWIM2COL = 1 only; otherwise these offsets read 0 and ignore writes)
`define REG_IM_CFG       8'h40   // bit0 IM2COL (A from a raw HWC map), bit1 POOL (2x2 max into A)
`define REG_IM_ABASE     8'h44   // bank-local A word address of the raw map
`define REG_IM_CW        8'h48   // words per pixel, ceil(C/4)
`define REG_IM_OW        8'h4C   // output width
`define REG_IM_ROWJ      8'h50   // (W - OW + 1) * Cw
`define REG_IM_KRW       8'h54   // KW * Cw
`define REG_IM_KRJ       8'h58   // (W - KW) * Cw + 1
`define REG_PL_DST       8'h5C   // bank-local A word address of the pooled map
`define REG_PL_PH        8'h60   // pooled height
`define REG_PL_PW        8'h64   // pooled width
`define REG_PL_PSTEP     8'h68   // 2 * Cw_out
`define REG_PL_RSTEP     8'h6C   // (2*OW - 2*(PW-1)) * Cw_out
`define REG_PL_DOWN      8'h70   // OW * Cw_out

// MODE bits
`define MODE_RELU        0
`define MODE_RAW         1
`define MODE_IMPL_BITS   2       // bits 1..0 are implemented; 7..2 reserved for Projects 1/3
`define MODE_AXK         6       // Project 3: MODE[7:6] = AXK (DRUM_RC only)

// Project 3 (APPROX_PLAN.md): AXM parameter values, the PE multiplier. ml/ax/cores.AXM_CODE mirrors them.
`define AXM_EXACT        0       // Project B's exact a * b (default)
`define AXM_TRUNC4       1
`define AXM_TRUNC6       2
`define AXM_TRUNC8       3
`define AXM_MITCHELL     4
`define AXM_DRUM3        5
`define AXM_DRUM4        6
`define AXM_DRUM5        7
`define AXM_DRUM_RC      8       // runtime k from MODE[7:6]: 00 -> 8 (exact), 01 -> 5, 10 -> 4, 11 -> 3
// Exact area controls for the PE synthesis (pe_mul / pe / pe_wrap only; accel_top accepts 0..8):
`define AXM_EXACT_SM     9       // the sign-magnitude wrapper around an exact unsigned 8 x 8 multiply
`define AXM_TRUNC0       10      // the TRUNC partial-product array with t = 0 and no compensation

// Address map: bus_addr[17:16] = 0 registers, 1 A buffer, 2 B buffer,
// 3 -> bus_addr[15] = 0 C buffer (0x30000), 1 P buffer (0x38000)
`define RGN_REG          2'd0
`define RGN_A            2'd1
`define RGN_B            2'd2
`define RGN_CP           2'd3

`endif
