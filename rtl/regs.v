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
// MP_IMPL != 0 (Project 1, MIXPREC_PLAN.md section 2.1): MODE[3:2] = PREC (lane mode) and
// MODE[5:4] = OUT_PREC (ReLU clamp ceiling of the output) are implemented; bits 7..6 (Project 3)
// still read 0. With MP_IMPL = 0 the MODE register is Project B's (bits 7..2 read 0).
// STATUS bit 2 = ERR (MP_IMPL != 0): set by a START with PREC = 11 (reserved; that GEMM completes
// with all-zero C), cleared by a START with a legal PREC, by writing 1 to it and by SOFT_RESET.
// OUT_PREC = 11 is reserved and behaves as 00 (clamp ceiling 127). With MP_IMPL = 0 ERR reads 0.
// S1 (EN_HWIM2COL = 1): IM_* and PL_* registers at 0x40-0x70 (16 bits, IM_CFG 2 bits). With
// EN_HWIM2COL = 0 they do not exist: those offsets read 0 and writes are ignored.
// AXM = DRUM_RC (Project 3, APPROX_PLAN.md section 2.3): MODE[7:6] = AXK, a separate 2-bit field
// that reads back at [7:6] (the controller latches it at START). With any other AXM it does not
// exist: MODE[7:6] reads 0 and writes to it are ignored, as in Project B. MODE[5:2] keep their
// Project 1 meaning (MP_IMPL != 0 only; AXM != 0 needs MP_IMPL = 0).
module regs #(
    parameter N_ARR       = 8,
    parameter EN_HWIM2COL = 0,
    parameter MP_IMPL     = 0,
    parameter AXM         = 0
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
    output wire        irq_done,
    output wire [1:0]  prec,         // Project 1: MODE[3:2] (0 when MP_IMPL = 0)
    output wire [1:0]  out_prec,     // Project 1: MODE[5:4] (0 when MP_IMPL = 0)
    output wire [1:0]  axk,          // Project 3: MODE[7:6] (0 unless AXM = DRUM_RC)
    output wire [1:0]  im_cfg,
    output wire [15:0] im_abase, im_cw, im_ow, im_rowj, im_krw, im_krj,
    output wire [15:0] pl_dst, pl_ph, pl_pw, pl_pstep, pl_rstep, pl_down
);
    localparam [31:0] ID = `ID_PREFIX | N_ARR;

    localparam MODE_W = (MP_IMPL != 0) ? 6 : `MODE_IMPL_BITS;
    reg [MODE_W-1:0] mode;
    reg                       done;

    assign relu     = mode[`MODE_RELU];
    assign raw      = mode[`MODE_RAW];
    assign irq_done = done;

    always @(posedge clk) begin
        if (rst) begin
            dim_m <= 16'd0; dim_n <= 16'd0; dim_k <= 16'd0;
            a_base <= 16'd0; b_base <= 16'd0; c_base <= 16'd0; p_base <= 16'd0;
            mode <= {MODE_W{1'b0}};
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
                    `REG_MODE:   mode   <= wdata[MODE_W-1:0];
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

    // ---------------------------------------------------------------- Project 1 MODE fields, ERR
    wire err;
    generate
        if (MP_IMPL != 0) begin : g_mpmode
            reg r_err;
            always @(posedge clk) begin
                if (rst)
                    r_err <= 1'b0;
                else if (start)                 // the controller latches PREC in this same cycle
                    r_err <= (mode[3:2] == 2'b11);
                else if (wr && ((addr == `REG_STATUS && wdata[2]) || (addr == `REG_CTRL && wdata[1])))
                    r_err <= 1'b0;
            end
            assign err      = r_err;
            assign prec     = mode[3:2];
            assign out_prec = mode[5:4];
        end else begin : g_nompmode
            assign err      = 1'b0;
            assign prec     = 2'b00;
            assign out_prec = 2'b00;
        end
    endgenerate

    // ---------------------------------------------------------------- Project 3 MODE[7:6] (AXK)
    generate
        if (AXM == `AXM_DRUM_RC) begin : g_axmode
            reg [1:0] r_axk;
            always @(posedge clk) begin
                if (rst)
                    r_axk <= 2'b00;
                else if (wr && addr == `REG_MODE)
                    r_axk <= wdata[`MODE_AXK +: 2];
            end
            assign axk = r_axk;
        end else begin : g_noaxmode
            assign axk = 2'b00;
        end
    endgenerate

    // ---------------------------------------------------------------- S1 registers
    wire [31:0] s1_rdata;
    generate
        if (EN_HWIM2COL != 0) begin : g_s1
            reg [1:0]  cfg;
            reg [15:0] r_ab, r_cw, r_ow, r_rj, r_krw, r_krj, r_dst, r_ph, r_pw, r_ps, r_rs, r_dn;
            always @(posedge clk) begin
                if (rst) begin
                    cfg <= 2'd0;
                    r_ab <= 16'd0; r_cw <= 16'd0; r_ow <= 16'd0; r_rj <= 16'd0; r_krw <= 16'd0;
                    r_krj <= 16'd0; r_dst <= 16'd0; r_ph <= 16'd0; r_pw <= 16'd0; r_ps <= 16'd0;
                    r_rs <= 16'd0; r_dn <= 16'd0;
                end else if (wr) begin
                    case (addr)
                        `REG_IM_CFG:   cfg   <= wdata[1:0];
                        `REG_IM_ABASE: r_ab  <= wdata[15:0];
                        `REG_IM_CW:    r_cw  <= wdata[15:0];
                        `REG_IM_OW:    r_ow  <= wdata[15:0];
                        `REG_IM_ROWJ:  r_rj  <= wdata[15:0];
                        `REG_IM_KRW:   r_krw <= wdata[15:0];
                        `REG_IM_KRJ:   r_krj <= wdata[15:0];
                        `REG_PL_DST:   r_dst <= wdata[15:0];
                        `REG_PL_PH:    r_ph  <= wdata[15:0];
                        `REG_PL_PW:    r_pw  <= wdata[15:0];
                        `REG_PL_PSTEP: r_ps  <= wdata[15:0];
                        `REG_PL_RSTEP: r_rs  <= wdata[15:0];
                        `REG_PL_DOWN:  r_dn  <= wdata[15:0];
                        default: ;
                    endcase
                end
            end
            reg [31:0] mux;
            always @(*) begin
                case (addr)
                    `REG_IM_CFG:   mux = {30'd0, cfg};
                    `REG_IM_ABASE: mux = {16'd0, r_ab};
                    `REG_IM_CW:    mux = {16'd0, r_cw};
                    `REG_IM_OW:    mux = {16'd0, r_ow};
                    `REG_IM_ROWJ:  mux = {16'd0, r_rj};
                    `REG_IM_KRW:   mux = {16'd0, r_krw};
                    `REG_IM_KRJ:   mux = {16'd0, r_krj};
                    `REG_PL_DST:   mux = {16'd0, r_dst};
                    `REG_PL_PH:    mux = {16'd0, r_ph};
                    `REG_PL_PW:    mux = {16'd0, r_pw};
                    `REG_PL_PSTEP: mux = {16'd0, r_ps};
                    `REG_PL_RSTEP: mux = {16'd0, r_rs};
                    `REG_PL_DOWN:  mux = {16'd0, r_dn};
                    default:       mux = 32'd0;
                endcase
            end
            assign s1_rdata = mux;
            assign im_cfg = cfg;
            assign im_abase = r_ab; assign im_cw = r_cw; assign im_ow = r_ow; assign im_rowj = r_rj;
            assign im_krw = r_krw; assign im_krj = r_krj; assign pl_dst = r_dst; assign pl_ph = r_ph;
            assign pl_pw = r_pw; assign pl_pstep = r_ps; assign pl_rstep = r_rs; assign pl_down = r_dn;
        end else begin : g_nos1
            assign s1_rdata = 32'd0;
            assign im_cfg = 2'd0;
            assign im_abase = 16'd0; assign im_cw = 16'd0; assign im_ow = 16'd0; assign im_rowj = 16'd0;
            assign im_krw = 16'd0; assign im_krj = 16'd0; assign pl_dst = 16'd0; assign pl_ph = 16'd0;
            assign pl_pw = 16'd0; assign pl_pstep = 16'd0; assign pl_rstep = 16'd0; assign pl_down = 16'd0;
        end
    endgenerate

    always @(posedge clk) begin
        if (rst)
            rdata <= 32'd0;
        else if (rd) begin
            case (addr)
                `REG_STATUS:      rdata <= {29'd0, err, done, busy};
                `REG_DIM_M:       rdata <= {16'd0, dim_m};
                `REG_DIM_N:       rdata <= {16'd0, dim_n};
                `REG_DIM_K:       rdata <= {16'd0, dim_k};
                `REG_A_BASE:      rdata <= {16'd0, a_base};
                `REG_B_BASE:      rdata <= {16'd0, b_base};
                `REG_C_BASE:      rdata <= {16'd0, c_base};
                `REG_P_BASE:      rdata <= {16'd0, p_base};
                `REG_MODE:        rdata <= {{(32-MODE_W){1'b0}}, mode} | {24'd0, axk, 6'd0};
                `REG_PERF_CYCLES: rdata <= perf_cycles;
                `REG_PERF_MAC:    rdata <= perf_mac;
                `REG_PERF_STALLS: rdata <= perf_stalls;
                `REG_ID:          rdata <= ID;
                default:          rdata <= s1_rdata; // CTRL and unmapped offsets read 0 (S1 regs if present)
            endcase
        end
    end
endmodule
`default_nettype wire
