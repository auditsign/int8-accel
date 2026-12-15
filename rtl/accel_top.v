`default_nettype none
`include "accel_defines.vh"
// accel_top - INT8 output-stationary systolic GEMM accelerator (PROJECT_B_PLAN.md section 2.3).
//
// Host bus: one 32-bit word per access, byte address bus_addr[17:0]; read data arrives with
// bus_rvalid one cycle after bus_re. Address map:
//   0x00000-0x000FF registers | 0x10000 A buffer | 0x20000 B buffer | 0x30000 C buffer |
//   0x38000 P buffer
// The host must not access the buffers while STATUS.BUSY is set (the engine owns them).
//
// EN_HWIM2COL (stretch goal S1, default 0 = Project B): hardware im2col from a raw HWC feature
// map (feed_a), a 2x2 max-pool pass into the A buffer (pool_unit), the A broadcast window and
// the IM_*/PL_* registers. With 0, none of it exists and behaviour and cycle counts are Project B's.
// EN_DBUF (stretch goal S2, default 0): PE drain shadows, so a tile drains through the PPU while
// the next tile computes (see controller.v). With 0 the shadows and the drain engine do not exist.
// DATAFLOW (stretch goal S4, default 0 = Project B's output-stationary engine): 1 selects the
// weight-stationary engine (ws_controller, ws_array, ws_acc, a second feed_b as the A row
// fetcher) behind the same registers, buffers, PPU and C writer. S4 is only defined with
// EN_HWIM2COL = 0 and EN_DBUF = 0.
// AXM (Project 3, APPROX_PLAN.md, default 0 = EXACT = Project B): the PE multiplier, exact or one
// of the approximate multipliers (rtl/ax). With AXM = DRUM_RC, MODE[7:6] = AXK selects k at run
// time (latched at START, broadcast to every PE). AXM != 0 needs MP_IMPL = 0 and DATAFLOW = 0.
// AX_LOA (Project 3 stretch goal S2, default 0 = Project B): the number of low accumulator bits that
// use a lower-part-OR adder in every PE (rtl/pe.v); 1..16, with MP_IMPL = 0 and DATAFLOW = 0.
// AXM 9 and 10 (EXACT_SM, TRUNC0) are PE-level area controls and are refused here.
module accel_top #(
    parameter N_ARR      = 8,
    parameter PPU_STAGES = 3,
    parameter A_BYTES    = 16384,
    parameter B_BYTES    = 16384,
    parameter C_BYTES    = 16384,
    parameter P_CH       = 256,
    parameter EN_HWIM2COL = 0,
    parameter EN_DBUF    = 0,
    parameter DATAFLOW   = 0,
    parameter ACC_ROWS   = 1024,
    parameter MP_IMPL    = 0,       // Project 1 PE multiplier: 0 NONE (Project B), 1 MUX, 2 BRICK
    parameter AXM        = 0,       // Project 3 PE multiplier: 0 EXACT (Project B), 1..8 (accel_defines.vh)
    parameter AX_LOA     = 0        // Project 3 S2: LOA low accumulator bits, 0 = exact adder (Project B)
) (
    input  wire        clk,
    input  wire        rst,
    input  wire [17:0] bus_addr,
    input  wire [31:0] bus_wdata,
    input  wire        bus_we,
    input  wire        bus_re,
    output wire [31:0] bus_rdata,
    output reg         bus_rvalid,
    output wire        irq_done
);
    // The A feeder's conflict-free bank argument needs NB to divide 4, and the bank indices in
    // feed_a, feed_b and c_writer are 2 bits wide: only N_ARR = 4, 8, 16 are supported.
    // Any other value fails at elaboration (the module below does not exist).
    generate
        if (N_ARR != 4 && N_ARR != 8 && N_ARR != 16) begin : g_bad_n_arr
            unsupported_N_ARR_must_be_4_8_or_16 u_stop ();
        end
        if (DATAFLOW != 0 && (EN_HWIM2COL != 0 || EN_DBUF != 0)) begin : g_bad_ws
            weight_stationary_needs_EN_HWIM2COL_0_and_EN_DBUF_0 u_stop ();
        end
        // Project 1 lanes need the output-stationary engine with host im2col: S1's hardware
        // im2col reads one channel per byte, and the S4 engine has its own PE.
        if (MP_IMPL < 0 || MP_IMPL > 2) begin : g_bad_mp
            unsupported_MP_IMPL_must_be_0_1_or_2 u_stop ();
        end
        if (MP_IMPL != 0 && (DATAFLOW != 0 || EN_HWIM2COL != 0)) begin : g_bad_mp_mix
            mixed_precision_needs_DATAFLOW_0_and_EN_HWIM2COL_0 u_stop ();
        end
        // Project 3: the approximate multipliers replace the output-stationary PE's pe_mul. They
        // are not combined with Project 1's lane multipliers (APPROX_PLAN.md 2.1), and the S4
        // engine has its own PE (ws_pe, exact).
        if (AXM < 0 || AXM > 8) begin : g_bad_axm
            unsupported_AXM_must_be_0_to_8 u_stop ();
        end
        if (AXM != 0 && MP_IMPL != 0) begin : g_bad_axm_mp
            approximate_multipliers_need_MP_IMPL_0 u_stop ();
        end
        if (AXM != 0 && DATAFLOW != 0) begin : g_bad_axm_ws
            approximate_multipliers_need_DATAFLOW_0 u_stop ();
        end
        if (AX_LOA < 0 || AX_LOA > 16) begin : g_bad_loa
            unsupported_AX_LOA_must_be_0_to_16 u_stop ();
        end
        if (AX_LOA != 0 && (MP_IMPL != 0 || DATAFLOW != 0)) begin : g_bad_loa_cfg
            approximate_accumulation_needs_MP_IMPL_0_and_DATAFLOW_0 u_stop ();
        end
    endgenerate

    localparam NB     = N_ARR / 4;
    localparam ABW    = $clog2(A_BYTES / 4 / NB);
    localparam BBW    = $clog2(B_BYTES / 4 / NB);
    localparam CBW    = $clog2(C_BYTES / 4 / NB);
    localparam PBW    = $clog2(P_CH * 2);
    localparam LANE_W = (N_ARR > 1) ? $clog2(N_ARR) : 1;

    // ---------------------------------------------------------------- bus decode
    wire [1:0] rgn    = bus_addr[17:16];
    wire       is_reg = (rgn == `RGN_REG);
    wire       is_buf = !is_reg;
    // buffer select: 0 A, 1 B, 2 C, 3 P
    wire [1:0] hbuf   = (rgn == `RGN_A) ? 2'd0 : (rgn == `RGN_B) ? 2'd1 : (bus_addr[15] ? 2'd3 : 2'd2);
    wire [13:0] hword = (rgn == `RGN_CP) ? {1'b0, bus_addr[14:2]} : bus_addr[15:2];

    reg rd_is_reg;
    always @(posedge clk) begin
        if (rst) begin
            bus_rvalid <= 1'b0;
            rd_is_reg  <= 1'b0;
        end else begin
            bus_rvalid <= bus_re;
            if (bus_re)
                rd_is_reg <= is_reg;
        end
    end

    // ---------------------------------------------------------------- registers
    wire        start, soft_rst, busy, done_pulse;
    wire [31:0] perf_cycles, perf_mac, perf_stalls, reg_rdata, buf_rdata;
    wire [15:0] dim_m, dim_n, dim_k, a_base, b_base, c_base, p_base;
    wire        relu, raw;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [1:0]  im_cfg;                    // S1: used by the output-stationary engine only
    wire [15:0] im_abase, im_cw, im_ow, im_rowj, im_krw, im_krj;
    wire [15:0] pl_dst, pl_ph, pl_pw, pl_pstep, pl_rstep, pl_down;   // used by pool_unit (S1)
    wire [1:0]  mode_prec, mode_oprec;     // Project 1 MODE fields (output-stationary engine only)
    wire [1:0]  mode_axk;                  // Project 3 MODE[7:6] (output-stationary engine only)
    /* verilator lint_on UNUSEDSIGNAL */

    regs #(.N_ARR(N_ARR), .EN_HWIM2COL(EN_HWIM2COL), .MP_IMPL(MP_IMPL), .AXM(AXM)) u_regs (
        .clk(clk), .rst(rst),
        .wr(bus_we && is_reg), .rd(bus_re && is_reg), .addr(bus_addr[7:0]),
        .wdata(bus_wdata), .rdata(reg_rdata),
        .start(start), .soft_rst(soft_rst), .busy(busy), .done_set(done_pulse),
        .perf_cycles(perf_cycles), .perf_mac(perf_mac), .perf_stalls(perf_stalls),
        .dim_m(dim_m), .dim_n(dim_n), .dim_k(dim_k),
        .a_base(a_base), .b_base(b_base), .c_base(c_base), .p_base(p_base),
        .relu(relu), .raw(raw), .irq_done(irq_done),
        .im_cfg(im_cfg), .im_abase(im_abase), .im_cw(im_cw), .im_ow(im_ow), .im_rowj(im_rowj),
        .im_krw(im_krw), .im_krj(im_krj), .pl_dst(pl_dst), .pl_ph(pl_ph), .pl_pw(pl_pw),
        .pl_pstep(pl_pstep), .pl_rstep(pl_rstep), .pl_down(pl_down),
        .prec(mode_prec), .out_prec(mode_oprec), .axk(mode_axk)
    );

    assign bus_rdata = rd_is_reg ? reg_rdata : buf_rdata;

    // SOFT_RESET resets the engine (not the buffers or the configuration registers).
    wire erst = rst || soft_rst;

    // ---------------------------------------------------------------- engine wires
    // Driven by the selected engine (g_os or g_ws below), used by the shared blocks.
    wire              p_en, prm_we, prm_sel, b_issue, fb_clr, cw_clr;
    wire              ppu_valid, ppu_relu, ppu_raw;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [1:0]        e_prec, e_oprec;     // Project 1: latched PREC / OUT_PREC (0 for g_ws)
    /* verilator lint_on UNUSEDSIGNAL */
    wire [PBW-1:0]    p_addr;
    wire [31:0]       p_rdata, prm_data;
    wire [LANE_W-1:0] prm_lane;
    wire [15:0]       b_tptr, nb_row, c_tptr, c_stride;
    wire [7:0]        n_t;
    /* verilator lint_off UNUSEDSIGNAL */
    wire              pool_done;           // S1: used by the output-stationary engine only
    wire              pool_start;          // used by pool_unit (S1)
    /* verilator lint_on UNUSEDSIGNAL */

    // ---------------------------------------------------------------- buffers
    wire [NB-1:0]     a_en, b_en, c_we;
    wire [NB*ABW-1:0] a_addr;
    wire [NB*BBW-1:0] b_addr;
    wire [NB*CBW-1:0] c_addr;
    wire [NB*32-1:0]  a_rdata, b_rdata, c_wdata;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [NB*32-1:0]  c_rdata;             // engine C read data, used by pool_unit (S1)
    /* verilator lint_on UNUSEDSIGNAL */
    wire              a_bwe;
    wire [ABW-1:0]    a_baddr;
    wire [31:0]       a_bwdata;
    wire [NB-1:0]     c_re;
    wire [CBW-1:0]    c_raddr;

    buffers #(.N_ARR(N_ARR), .A_BYTES(A_BYTES), .B_BYTES(B_BYTES), .C_BYTES(C_BYTES),
              .P_CH(P_CH), .EN_HWIM2COL(EN_HWIM2COL)) u_buf (
        .clk(clk), .rst(rst),
        .h_en((bus_we || bus_re) && is_buf), .h_we(bus_we), .h_buf(hbuf), .h_word(hword),
        .h_wdata(bus_wdata), .h_rdata(buf_rdata), .eng(busy),
        .a_en(a_en), .a_addr(a_addr), .a_rdata(a_rdata),
        .b_en(b_en), .b_addr(b_addr), .b_rdata(b_rdata),
        .c_we(c_we), .c_addr(c_addr), .c_wdata(c_wdata),
        .p_en(p_en), .p_addr(p_addr), .p_rdata(p_rdata),
        .a_bwe(a_bwe), .a_baddr(a_baddr), .a_bwdata(a_bwdata),
        .c_re(c_re), .c_raddr(c_raddr), .c_rdata(c_rdata)
    );

    // ---------------------------------------------------------------- S1 pool unit
    generate
        if (EN_HWIM2COL != 0) begin : g_pool
            /* verilator lint_off UNUSEDSIGNAL */
            wire pool_busy;
            /* verilator lint_on UNUSEDSIGNAL */
            pool_unit #(.NB(NB), .CBW(CBW), .ABW(ABW)) u_pool (
                .clk(clk), .rst(erst), .start(pool_start),
                .c_base(c_base), .cw(nb_row), .ph(pl_ph), .pw(pl_pw), .pstep(pl_pstep),
                .rstep(pl_rstep), .down(pl_down), .dst(pl_dst),
                .busy(pool_busy), .done(pool_done),
                .c_re(c_re), .c_raddr(c_raddr), .c_rdata(c_rdata),
                .a_we(a_bwe), .a_waddr(a_baddr), .a_wdata(a_bwdata)
            );
        end else begin : g_nopool
            assign pool_done = 1'b0;
            assign c_re      = {NB{1'b0}};
            assign c_raddr   = {CBW{1'b0}};
            assign a_bwe     = 1'b0;
            assign a_baddr   = {ABW{1'b0}};
            assign a_bwdata  = 32'd0;
        end
    endgenerate

    // ---------------------------------------------------------------- engines
    wire [N_ARR*8-1:0]  b_vec;
    wire [N_ARR*32-1:0] acc_top, ppu_y;
    wire                ppu_out_valid;

    generate
        if (DATAFLOW == 0) begin : g_os
            // Output-stationary engine (Project B)
            wire              cfg_load, tile_clr, a_run, arr_shift, cap, dshift;
            wire [15:0]       kw, a_tptr;
            wire [7:0]        m_t, wk_idx;
            wire              im_on, wk_rst, wk_step;
            wire [N_ARR*8-1:0] a_row;
            wire [1:0]        run_prec;     // Project 1: latched at START, broadcast to every PE
            wire [1:0]        run_oprec;    // Project 1: output clamp ceiling
            wire [1:0]        run_axk;      // Project 3: DRUM_RC k, latched at START, broadcast to every PE

            controller #(.N_ARR(N_ARR), .PPU_STAGES(PPU_STAGES), .PBW(PBW),
                         .EN_HWIM2COL(EN_HWIM2COL), .EN_DBUF(EN_DBUF), .MP_IMPL(MP_IMPL), .AXM(AXM)) u_ctrl (
                .clk(clk), .rst(erst), .start(start),
                .dim_m(dim_m), .dim_n(dim_n), .dim_k(dim_k),
                .a_base(a_base), .b_base(b_base), .c_base(c_base), .p_base(p_base),
                .relu(relu), .raw(raw), .busy(busy), .done_pulse(done_pulse),
                .perf_cycles(perf_cycles), .perf_mac(perf_mac), .perf_stalls(perf_stalls),
                .p_en(p_en), .p_addr(p_addr), .p_rdata(p_rdata),
                .prm_we(prm_we), .prm_lane(prm_lane), .prm_sel(prm_sel), .prm_data(prm_data),
                .cfg_load(cfg_load), .tile_clr(tile_clr), .a_run(a_run), .kw(kw), .a_tptr(a_tptr),
                .m_t(m_t), .b_issue(b_issue), .b_tptr(b_tptr), .nb_row(nb_row), .n_t(n_t),
                .arr_shift(arr_shift), .ppu_valid(ppu_valid), .ppu_relu(ppu_relu), .ppu_raw(ppu_raw),
                .c_tptr(c_tptr), .c_stride(c_stride),
                .im_en(im_cfg[0]), .pool_en(im_cfg[1]), .pool_done(pool_done), .im_on(im_on),
                .wk_rst(wk_rst), .wk_step(wk_step), .wk_idx(wk_idx), .pool_start(pool_start),
                .cap(cap), .dshift(dshift), .cw_clr(cw_clr),
                .prec(mode_prec), .out_prec(mode_oprec), .run_prec(run_prec), .run_oprec(run_oprec),
                .axk(mode_axk), .run_axk(run_axk)
            );

            feed_a #(.N_ARR(N_ARR), .ABW(ABW), .EN_HWIM2COL(EN_HWIM2COL)) u_fa (
                .clk(clk), .rst(erst), .cfg_load(cfg_load), .kw(kw), .clr(tile_clr), .run(a_run),
                .rb0(a_tptr), .m_t(m_t), .bank_en(a_en), .bank_addr(a_addr), .bank_rdata(a_rdata),
                .a_row(a_row),
                .im_en(im_on), .im_abase(im_abase), .im_cw(im_cw), .im_ow(im_ow), .im_rowj(im_rowj),
                .im_krw(im_krw), .im_krj(im_krj), .wk_rst(wk_rst), .wk_step(wk_step), .wk_idx(wk_idx)
            );

            systolic_array #(.N_ARR(N_ARR), .EN_DBUF(EN_DBUF), .MP_IMPL(MP_IMPL), .AXM(AXM), .AX_LOA(AX_LOA)) u_arr (
                .clk(clk), .rst(erst), .clr(tile_clr), .shift(arr_shift),
                .a_left(a_row), .b_top(b_vec), .acc_top(acc_top), .cap(cap), .dshift(dshift),
                .prec(run_prec), .axk(run_axk)
            );
            assign fb_clr  = tile_clr;
            assign e_prec  = run_prec;
            assign e_oprec = run_oprec;
        end else begin : g_ws
            assign e_prec  = 2'b00;
            assign e_oprec = 2'b00;
            // Weight-stationary engine (stretch goal S4)
            localparam RW = $clog2(ACC_ROWS);
            wire              fa_clr, fa_issue, arr_clr, wload, acc_first, drain_re;
            wire [15:0]       fa_base, kw;
            wire [7:0]        k_t;
            wire [RW-1:0]     drain_row;
            wire [N_ARR*8-1:0]  a_vec;
            wire [N_ARR*32-1:0] psum_bot;

            ws_controller #(.N_ARR(N_ARR), .PPU_STAGES(PPU_STAGES), .PBW(PBW),
                            .ACC_ROWS(ACC_ROWS)) u_ctrl (
                .clk(clk), .rst(erst), .start(start),
                .dim_m(dim_m), .dim_n(dim_n), .dim_k(dim_k),
                .a_base(a_base), .b_base(b_base), .c_base(c_base), .p_base(p_base),
                .relu(relu), .raw(raw), .busy(busy), .done_pulse(done_pulse),
                .perf_cycles(perf_cycles), .perf_mac(perf_mac), .perf_stalls(perf_stalls),
                .p_en(p_en), .p_addr(p_addr), .p_rdata(p_rdata),
                .prm_we(prm_we), .prm_lane(prm_lane), .prm_sel(prm_sel), .prm_data(prm_data),
                .fb_clr(fb_clr), .fb_base(b_tptr), .fb_issue(b_issue), .nb_row(nb_row), .n_t(n_t),
                .fa_clr(fa_clr), .fa_base(fa_base), .fa_issue(fa_issue), .kw(kw), .k_t(k_t),
                .arr_clr(arr_clr), .wload(wload), .acc_first(acc_first),
                .drain_re(drain_re), .drain_row(drain_row),
                .ppu_valid(ppu_valid), .ppu_relu(ppu_relu), .ppu_raw(ppu_raw),
                .cw_clr(cw_clr), .c_tptr(c_tptr), .c_stride(c_stride)
            );

            // A row fetcher: the same banked, conflict-free fetch as feed_b, one row segment
            // A[m][k0 .. k0+N_ARR-1] per issue (stride kw words), bytes past k_t masked to 0.
            feed_b #(.N_ARR(N_ARR), .BBW(ABW)) u_fa (
                .clk(clk), .rst(erst), .clr(fa_clr), .bbase(fa_base), .nb_row(kw),
                .issue(fa_issue), .n_t(k_t), .bank_en(a_en), .bank_addr(a_addr),
                .bank_rdata(a_rdata), .b_vec(a_vec)
            );

            ws_array #(.N_ARR(N_ARR)) u_arr (
                .clk(clk), .rst(erst), .clr(arr_clr), .wload(wload),
                .b_top(b_vec), .a_vec(a_vec), .psum_bot(psum_bot)
            );

            ws_acc #(.N_ARR(N_ARR), .ROWS(ACC_ROWS)) u_acc (
                .clk(clk), .rst(erst), .clr(arr_clr), .first(acc_first), .a_issue(fa_issue),
                .psum_bot(psum_bot), .drain_re(drain_re), .drain_row(drain_row), .acc_out(acc_top)
            );
            assign pool_start = 1'b0;
        end
    endgenerate

    feed_b #(.N_ARR(N_ARR), .BBW(BBW)) u_fb (
        .clk(clk), .rst(erst), .clr(fb_clr), .bbase(b_tptr), .nb_row(nb_row),
        .issue(b_issue), .n_t(n_t), .bank_en(b_en), .bank_addr(b_addr), .bank_rdata(b_rdata),
        .b_vec(b_vec)
    );

    ppu #(.N_ARR(N_ARR), .PPU_STAGES(PPU_STAGES)) u_ppu (
        .clk(clk), .rst(erst), .prm_we(prm_we), .prm_lane(prm_lane), .prm_sel(prm_sel),
        .prm_data(prm_data), .in_valid(ppu_valid), .in_relu(ppu_relu), .in_raw(ppu_raw),
        .in_acc(acc_top), .out_valid(ppu_out_valid), .out_y(ppu_y)
    );

    // ---------------------------------------------------------------- Project 1 output stage
    // OUT_PREC clamp: with ReLU, INT8 outputs are clamped to the next layer's activation range,
    // [0, 15] (OUT_PREC 01) or [0, 3] (10); 00 and the reserved 11 keep [0, 127]. The PPU has
    // already clamped to [0, 127], and clamp(clamp(v, 0, 127), 0, hi) = clamp(v, 0, hi) for
    // hi <= 127, so this is the section 2.1 clamp. Without ReLU, and in RAW mode, outputs are
    // unchanged. PREC 11 (reserved): every output of the GEMM is written as 0 (STATUS.ERR is set).
    // PREC and OUT_PREC are latched at START, so they are constant while the PPU drains.
    wire [N_ARR*32-1:0] cw_y;
    generate
        if (MP_IMPL != 0) begin : g_oclamp
            wire       perr = (e_prec == 2'b11);
            wire       clmp = ppu_relu && !ppu_raw;
            wire [7:0] hi   = (e_oprec == 2'b01) ? 8'd15 : (e_oprec == 2'b10) ? 8'd3 : 8'd127;
            genvar gl;
            for (gl = 0; gl < N_ARR; gl = gl + 1) begin : g_lane
                wire [31:0] y = ppu_y[gl*32 +: 32];
                assign cw_y[gl*32 +: 32] = perr ? 32'd0 :
                                           (clmp && y[7:0] > hi) ? {24'd0, hi} : y;
            end
        end else begin : g_noclamp
            assign cw_y = ppu_y;
        end
    endgenerate

    c_writer #(.N_ARR(N_ARR), .CBW(CBW)) u_cw (
        .clk(clk), .rst(erst), .clr(cw_clr), .c_tile_base(c_tptr), .c_stride(c_stride),
        .raw(ppu_raw), .n_t(n_t), .in_valid(ppu_out_valid), .in_y(cw_y),
        .bank_we(c_we), .bank_addr(c_addr), .bank_wdata(c_wdata)
    );
endmodule
`default_nettype wire
