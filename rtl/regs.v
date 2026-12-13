`default_nettype none
`include "accel_defines.vh"
// regs - control/status register block (PROJECT_B_PLAN.md section 2.3).
//
// CTRL:   bit0 START, bit1 SOFT_RESET; both self-clearing (one-cycle pulses, read as 0).
//         START is ignored while BUSY and clears DONE.
// STATUS: bit0 BUSY (live), bit1 DONE (sticky, write 1 to clear; also cleared by SOFT_RESET).
// MODE:   bit0 RELU, bit1 RAW_INT32_OUT. Bits 7..2 are reserved for the follow-on projects:
//         they read as 0 and writes to them are ignored.
// DIM_*, *_BASE hold 16 bits (the buffers need at most 14); the upper bits read as 0.
// Reads return data one cycle after rd.
module regs #(
    parameter N_ARR = 8
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        wr,
    input  wire        rd,
    input  wire [7:0]  addr,
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire [31:0] wdata,       // registers implement at most 16 bits
    /* verilator lint_on UNUSEDSIGNAL */
    output reg  [31:0] rdata,
    output reg         start,
    output reg         soft_rst,
    input  wire        busy,
    input  wire        done_set,
    input  wire [31:0] perf_cycles,
    input  wire [31:0] perf_mac,
    input  wire [31:0] perf_stalls,
    output reg  [15:0] dim_m,
    output reg  [15:0] dim_n,
    output reg  [15:0] dim_k,
    output reg  [15:0] a_base,
    output reg  [15:0] b_base,
    output reg  [15:0] c_base,
    output reg  [15:0] p_base,
    output wire        relu,
    output wire        raw,
    output wire        irq_done
);
    localparam [31:0] ID = `ID_PREFIX | N_ARR;

    reg [`MODE_IMPL_BITS-1:0] mode;
    reg                       done;

    assign relu     = mode[`MODE_RELU];
    assign raw      = mode[`MODE_RAW];
    assign irq_done = done;

    always @(posedge clk) begin
        if (rst) begin
            dim_m <= 16'd0; dim_n <= 16'd0; dim_k <= 16'd0;
            a_base <= 16'd0; b_base <= 16'd0; c_base <= 16'd0; p_base <= 16'd0;
            mode <= {`MODE_IMPL_BITS{1'b0}};
            start <= 1'b0; soft_rst <= 1'b0; done <= 1'b0;
        end else begin
            start    <= wr && addr == `REG_CTRL && wdata[0] && !busy;
            soft_rst <= wr && addr == `REG_CTRL && wdata[1];
            if (wr) begin
                case (addr)
                    `REG_DIM_M:  dim_m  <= wdata[15:0];
                    `REG_DIM_N:  dim_n  <= wdata[15:0];
                    `REG_DIM_K:  dim_k  <= wdata[15:0];
                    `REG_A_BASE: a_base <= wdata[15:0];
                    `REG_B_BASE: b_base <= wdata[15:0];
                    `REG_C_BASE: c_base <= wdata[15:0];
                    `REG_P_BASE: p_base <= wdata[15:0];
                    `REG_MODE:   mode   <= wdata[`MODE_IMPL_BITS-1:0];
                    default: ;
                endcase
            end
            // DONE: set by the controller; cleared in the write cycle itself by W1C, by a START
            // write and by a SOFT_RESET write (so the very next STATUS read already sees 0).
            if (done_set)
                done <= 1'b1;
            else if (wr && ((addr == `REG_STATUS && wdata[1]) ||
                            (addr == `REG_CTRL && (wdata[1] || (wdata[0] && !busy)))))
                done <= 1'b0;
        end
    end

    always @(posedge clk) begin
        if (rst)
            rdata <= 32'd0;
        else if (rd) begin
            case (addr)
                `REG_STATUS:      rdata <= {30'd0, done, busy};
                `REG_DIM_M:       rdata <= {16'd0, dim_m};
                `REG_DIM_N:       rdata <= {16'd0, dim_n};
                `REG_DIM_K:       rdata <= {16'd0, dim_k};
                `REG_A_BASE:      rdata <= {16'd0, a_base};
                `REG_B_BASE:      rdata <= {16'd0, b_base};
                `REG_C_BASE:      rdata <= {16'd0, c_base};
                `REG_P_BASE:      rdata <= {16'd0, p_base};
                `REG_MODE:        rdata <= {{(32-`MODE_IMPL_BITS){1'b0}}, mode};
                `REG_PERF_CYCLES: rdata <= perf_cycles;
                `REG_PERF_MAC:    rdata <= perf_mac;
                `REG_PERF_STALLS: rdata <= perf_stalls;
                `REG_ID:          rdata <= ID;
                default:          rdata <= 32'd0;    // CTRL and unmapped offsets read 0
            endcase
        end
    end
endmodule
`default_nettype wire
