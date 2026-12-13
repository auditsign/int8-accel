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

// MODE bits
`define MODE_RELU        0
`define MODE_RAW         1
`define MODE_IMPL_BITS   2       // bits 1..0 are implemented; 7..2 reserved for Projects 1/3

// Address map: bus_addr[17:16] = 0 registers, 1 A buffer, 2 B buffer,
// 3 -> bus_addr[15] = 0 C buffer (0x30000), 1 P buffer (0x38000)
`define RGN_REG          2'd0
`define RGN_A            2'd1
`define RGN_B            2'd2
`define RGN_CP           2'd3

`endif
