`default_nettype none
`include "accel_defines.vh"
// controller - GEMM sequencer: tiles C over N (outer) and M (inner), streams K, drains through
// the PPU into C, and keeps the performance counters.
//
// States and durations (cycles; exact, mirrored by model/cycle_model.py):
//   IDLE         wait for START (config latched in the START cycle)
//   LOAD_PARAMS  2*n_t + 1  read b_q and {sh, m} of the n_t channels of this N tile into the PPU
//   TILE_SETUP   1          clr: zero the array, feeders and fetch pipelines; load tile pointers
//   STREAM       k_steps    one k-step per cycle (A fetches staggered, B rows issued)
//   FLUSH        m_t+n_t+1  until PE(m_t-1, n_t-1) holds its final sum (tau = k_steps+m_t+n_t+1)
//   DRAIN        m_t + PPU_STAGES (INT8) or 4*m_t + PPU_STAGES (RAW): rows leave the top of the
//                array into the PPU, one per cycle (RAW: one per 4 cycles, 4 write beats)
//   NEXT_TILE    1          next M tile, next N tile, or finish
//   POOL         4*PH*PW*cw + 1 (S1 only, pool enabled): 2x2 max-pool C into A (pool_unit)
//   DONE         1          raise DONE
// S1 (EN_HWIM2COL = 1) with im2col enabled: TILE_SETUP lasts N_ARR cycles, one per array row,
// while feed_a captures each row's output-pixel base address (wk_step / wk_idx).
//
// S2 (EN_DBUF = 1): double-buffered drain. A separate drain engine (dbusy, dcnt) runs the DRAIN
// sequence above (same length, same PPU/C-writer timing) from the PE shadow registers, in parallel
// with the next tile. The DRAIN state becomes CAPTURE: it waits until the engine is idle, then
// copies every accumulator into its shadow (cap, 1 cycle) and starts the engine. NEXT_TILE waits
// for the engine before leaving an N tile (LOAD_PARAMS rewrites the PPU parameters, POOL reads C,
// DONE ends the command), so only drains inside an N tile overlap computation:
//   CAPTURE = 1 + max(0, D_prev - (SETUP + k_steps + m_t + n_t + 2)) cycles, D_prev = previous
//             tile's drain length (r*m_t + PPU_STAGES) when it is in the same N tile, else 1
//   NEXT_TILE = 1, or D + 1 after the last M tile of an N tile
//
// k_steps is the number of byte steps streamed per tile and also sets the A row stride
// (kw = ceil(k_steps / 4) words). In Project B it equals DIM_K; it is a single wire so a
// follow-on project can redefine it in one place.
//
// MP_IMPL != 0 (Project 1, MIXPREC_PLAN.md section 2.1): PREC and OUT_PREC are latched at START
// (run_prec, run_oprec) and broadcast to the array and the output clamp, so they cannot change
// during a GEMM. With MP_IMPL = 0 both are constant 0 (P8, Project B).
// AXM = DRUM_RC (Project 3, APPROX_PLAN.md section 2.3): AXK (MODE[7:6]) is latched at START the
// same way (run_axk) and broadcast to every PE. With any other AXM, run_axk is constant 0.
//
// PERF_CYCLES counts every non-IDLE cycle of a GEMM. PERF_MAC_ACTIVE adds m_t*n_t per STREAM
// cycle (the useful MACs, M*N*K in total). PERF_STALLS counts LOAD_PARAMS, TILE_SETUP, DRAIN,
// NEXT_TILE and DONE cycles: everything except STREAM and FLUSH. All three clear at START.
module controller #(
    parameter N_ARR      = 8,
    parameter PPU_STAGES = 3,
    parameter PBW        = 9,
    parameter LANE_W     = (N_ARR > 1) ? $clog2(N_ARR) : 1,
    parameter EN_HWIM2COL = 0,
    parameter EN_DBUF    = 0,
    parameter MP_IMPL    = 0,
    parameter AXM        = 0
) (
    input  wire              clk,
    input  wire              rst,
    input  wire              start,
    input  wire [15:0]       dim_m,
    input  wire [15:0]       dim_n,
    input  wire [15:0]       dim_k,
    input  wire [15:0]       a_base,
    input  wire [15:0]       b_base,
    input  wire [15:0]       c_base,
    input  wire [15:0]       p_base,
    input  wire              relu,
    input  wire              raw,
    output wire              busy,
    output wire              done_pulse,
    output reg  [31:0]       perf_cycles,
    output reg  [31:0]       perf_mac,
    output reg  [31:0]       perf_stalls,
    // P buffer
    output wire              p_en,
    output wire [PBW-1:0]    p_addr,
    input  wire [31:0]       p_rdata,
    // PPU parameter port
    output reg               prm_we,
    output wire [LANE_W-1:0] prm_lane,
    output wire              prm_sel,
    output wire [31:0]       prm_data,
    // tile control
    output wire              cfg_load,
    output wire              tile_clr,
    output wire              a_run,
    output wire [15:0]       kw,
    output reg  [15:0]       a_tptr,
    output reg  [7:0]        m_t,
    output wire              b_issue,
    output reg  [15:0]       b_tptr,
    output wire [15:0]       nb_row,
    output reg  [7:0]        n_t,
    output wire              arr_shift,
    output wire              ppu_valid,
    output wire              ppu_relu,
    output wire              ppu_raw,
    output reg  [15:0]       c_tptr,
    output wire [15:0]       c_stride,
    // S1 (EN_HWIM2COL): im2col and pool enables (latched at START), walker and pool control
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire              im_en,
    input  wire              pool_en,
    input  wire              pool_done,
    /* verilator lint_on UNUSEDSIGNAL */
    output wire              im_on,
    output wire              wk_rst,
    output wire              wk_step,
    output wire [7:0]        wk_idx,
    output wire              pool_start,
    // S2 (EN_DBUF): shadow capture, shadow shift, C writer tile start
    output wire              cap,
    output wire              dshift,
    output wire              cw_clr,
    // Project 1 (MP_IMPL != 0): MODE fields in, latched copies out
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire [1:0]        prec,
    input  wire [1:0]        out_prec,
    /* verilator lint_on UNUSEDSIGNAL */
    output wire [1:0]        run_prec,
    output wire [1:0]        run_oprec,
    // Project 3 (AXM = DRUM_RC): MODE[7:6] in, latched copy out
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire [1:0]        axk,
    /* verilator lint_on UNUSEDSIGNAL */
    output wire [1:0]        run_axk
);
    localparam [3:0] S_IDLE = 4'd0, S_LOAD = 4'd1, S_SETUP = 4'd2, S_STREAM = 4'd3,
                     S_FLUSH = 4'd4, S_DRAIN = 4'd5, S_NEXT = 4'd6, S_DONE = 4'd7,
                     S_POOL = 4'd8;
    localparam LOG2N = $clog2(N_ARR);
    localparam integer NI = N_ARR;
    localparam integer NBI = N_ARR / 4;
    localparam integer PSI = PPU_STAGES;
    localparam [15:0] N16  = NI[15:0];
    localparam [15:0] NB16 = NBI[15:0];
    localparam [15:0] PS16 = PSI[15:0];

    reg [3:0]  state;
    reg        lim, lpool;          // S1 enables (constant 0 when EN_HWIM2COL = 0)
    localparam EN_S1 = (EN_HWIM2COL != 0);
    localparam EN_S2 = (EN_DBUF != 0);
    reg        dbusy;               // S2 drain engine active (constant 0 when EN_DBUF = 0)
    reg [15:0] lm, ln, lk, la, lc, lp;
    reg        lrelu, lraw;
    reg [15:0] m0, n0, c_col;
    reg [15:0] cnt;
    reg [15:0] mn_t;

    // ---------------------------------------------------------------- derived configuration
    // k_steps: byte steps streamed per tile. Project B: DIM_K. Project 1: ceil(K / pairs) with
    // pairs = 1, 2, 4 for P8, P4, P2 (section 2.1); the reserved PREC 11 runs with P8 timing.
    wire [15:0] k_steps;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [1:0]  kprec;                              // latched PREC (0 when MP_IMPL = 0)
    /* verilator lint_on UNUSEDSIGNAL */
    generate
        if (MP_IMPL == 0) begin : g_k8
            assign k_steps = lk;
        end else begin : g_kmp
            assign k_steps = (kprec == 2'b01) ? ((lk + 16'd1) >> 1) :
                             (kprec == 2'b10) ? ((lk + 16'd3) >> 2) : lk;
        end
    endgenerate
    assign kw       = (k_steps + 16'd3) >> 2;
    assign nb_row   = (ln + 16'd3) >> 2;
    assign c_stride = lraw ? ln : nb_row;

    // min(N_ARR, remaining) for the tile sizes
    function [7:0] tile_len;
        input [15:0] rem;
        tile_len = (rem >= N16) ? N16[7:0] : rem[7:0];
    endfunction

    wire [15:0] m_next   = m0 + N16;
    wire [15:0] n_next   = n0 + N16;
    wire        more_m   = m_next < lm;
    wire        more_n   = n_next < ln;
    wire [15:0] col_step = lraw ? N16 : NB16;
    wire [15:0] mt16     = {8'd0, m_t};
    wire [15:0] nt16     = {8'd0, n_t};
    wire [15:0] drain_last = (lraw ? {mt16[13:0], 2'b00} : mt16) + PS16 - 16'd1;
    wire        zero_dim = (dim_m == 16'd0) || (dim_n == 16'd0) || (dim_k == 16'd0);

    // ---------------------------------------------------------------- state machine
    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE;
            lm <= 16'd0; ln <= 16'd0; lk <= 16'd0; la <= 16'd0; lc <= 16'd0; lp <= 16'd0;
            lrelu <= 1'b0; lraw <= 1'b0; lim <= 1'b0; lpool <= 1'b0;
            m0 <= 16'd0; n0 <= 16'd0; c_col <= 16'd0; cnt <= 16'd0; mn_t <= 16'd0;
            m_t <= 8'd0; n_t <= 8'd0;
            a_tptr <= 16'd0; b_tptr <= 16'd0; c_tptr <= 16'd0;
        end else begin
            case (state)
                S_IDLE: if (start) begin
                    lm <= dim_m; ln <= dim_n; lk <= dim_k;
                    la <= a_base; lc <= c_base; lp <= p_base;
                    lrelu <= relu; lraw <= raw;
                    lim <= EN_S1 && im_en; lpool <= EN_S1 && pool_en;
                    m0 <= 16'd0; n0 <= 16'd0; c_col <= 16'd0; cnt <= 16'd0;
                    a_tptr <= a_base; b_tptr <= b_base; c_tptr <= c_base;
                    n_t <= tile_len(dim_n);
                    state <= zero_dim ? S_DONE : S_LOAD;
                end
                S_LOAD: begin
                    if (cnt == {nt16[14:0], 1'b0}) begin      // the last parameter word is back
                        cnt   <= 16'd0;
                        m_t   <= tile_len(lm - m0);
                        state <= S_SETUP;
                    end else
                        cnt <= cnt + 16'd1;
                end
                S_SETUP: begin
                    mn_t  <= mt16 * nt16;
                    if (lim && cnt != N16 - 16'd1)
                        cnt <= cnt + 16'd1;          // S1: one setup cycle per array row
                    else begin
                        cnt   <= 16'd0;
                        state <= S_STREAM;
                    end
                end
                S_STREAM: begin
                    if (cnt == k_steps - 16'd1) begin
                        cnt   <= 16'd0;
                        state <= S_FLUSH;
                    end else
                        cnt <= cnt + 16'd1;
                end
                S_FLUSH: begin
                    if (cnt == mt16 + nt16) begin
                        cnt   <= 16'd0;
                        state <= S_DRAIN;
                    end else
                        cnt <= cnt + 16'd1;
                end
                S_DRAIN: begin
                    if (EN_S2) begin
                        if (!dbusy)                  // cap: the shadows take this tile's sums
                            state <= S_NEXT;
                    end else if (cnt == drain_last) begin
                        cnt   <= 16'd0;
                        state <= S_NEXT;
                    end else
                        cnt <= cnt + 16'd1;
                end
                S_NEXT: begin
                    if (more_m) begin
                        m0     <= m_next;
                        m_t    <= tile_len(lm - m_next);
                        a_tptr <= a_tptr + (kw << LOG2N);
                        c_tptr <= c_tptr + (c_stride << LOG2N);
                        state  <= S_SETUP;
                    end else if (EN_S2 && dbusy) begin
                        // S2: hold until the last tile of this N tile has drained
                    end else if (more_n) begin
                        n0     <= n_next;
                        n_t    <= tile_len(ln - n_next);
                        m0     <= 16'd0;
                        c_col  <= c_col + col_step;
                        a_tptr <= la;
                        b_tptr <= b_tptr + NB16;
                        c_tptr <= lc + c_col + col_step;
                        state  <= S_LOAD;
                    end else
                        state  <= lpool ? S_POOL : S_DONE;
                end
                S_POOL: if (pool_done) state <= S_DONE;
                default: state <= S_IDLE;   // S_DONE
            endcase
        end
    end

    assign busy       = (state != S_IDLE);
    assign done_pulse = (state == S_DONE);

    // ---------------------------------------------------------------- LOAD_PARAMS: P reads
    // Word s of the tile's parameters (s = 0 .. 2*n_t-1) is read in LOAD cycle s and written
    // into PPU lane s/2 (b_q for even s, {sh, m} for odd s) one cycle later.
    wire        p_rd = (state == S_LOAD) && (cnt < {nt16[14:0], 1'b0});
    /* verilator lint_off UNUSEDSIGNAL */
    wire [15:0] p_w  = lp + {n0[14:0], 1'b0} + cnt;
    /* verilator lint_on UNUSEDSIGNAL */
    reg  [LANE_W:0] s_d;
    always @(posedge clk) begin
        if (rst) begin
            prm_we <= 1'b0;
            s_d    <= {(LANE_W+1){1'b0}};
        end else begin
            prm_we <= p_rd;
            s_d    <= cnt[LANE_W:0];
        end
    end
    assign p_en     = p_rd;
    assign p_addr   = p_w[PBW-1:0];
    assign prm_lane = s_d[LANE_W:1];
    assign prm_sel  = s_d[0];
    assign prm_data = p_rdata;
    assign cfg_load = (state == S_LOAD) && (cnt == 16'd0);

    // ---------------------------------------------------------------- S1 control
    assign im_on      = lim;
    assign wk_rst     = (state == S_LOAD);
    assign wk_step    = (state == S_SETUP) && lim;
    assign wk_idx     = cnt[7:0];
    assign pool_start = (state == S_NEXT) && !more_m && !more_n && lpool && !dbusy;

    // ---------------------------------------------------------------- tile control
    assign tile_clr  = (state == S_SETUP);
    assign a_run     = (state == S_STREAM) || (state == S_FLUSH);
    assign b_issue   = (state == S_STREAM);
    // DRAIN: INT8 captures a row in cycles 0..m_t-1; RAW in cycles 0, 4, .., 4*(m_t-1).
    wire   drain_row = lraw ? ((cnt[1:0] == 2'd0) && ({2'b00, cnt[15:2]} < mt16)) : (cnt < mt16);
    assign arr_shift = !EN_S2 && (state == S_DRAIN) && drain_row;

    // ---------------------------------------------------------------- S2 drain engine
    // Started by cap with this tile's m_t; replays the DRAIN timing on its own counter. The C
    // writer starts the tile at cap, while c_tptr still points at the captured tile (it advances
    // in NEXT_TILE). n_t cannot change under the engine: NEXT_TILE waits before a new N tile.
    reg  [15:0] dcnt;
    reg  [7:0]  d_mt;
    wire [15:0] dmt16  = {8'd0, d_mt};
    wire [15:0] d_last = (lraw ? {dmt16[13:0], 2'b00} : dmt16) + PS16 - 16'd1;
    wire        d_row  = lraw ? ((dcnt[1:0] == 2'd0) && ({2'b00, dcnt[15:2]} < dmt16)) : (dcnt < dmt16);
    assign cap    = EN_S2 && (state == S_DRAIN) && !dbusy;
    assign dshift = dbusy && d_row;
    always @(posedge clk) begin
        if (rst) begin
            dbusy <= 1'b0;
            dcnt  <= 16'd0;
            d_mt  <= 8'd0;
        end else if (cap) begin
            dbusy <= 1'b1;
            dcnt  <= 16'd0;
            d_mt  <= m_t;
        end else if (dbusy) begin
            if (dcnt == d_last)
                dbusy <= 1'b0;
            else
                dcnt <= dcnt + 16'd1;
        end
    end
    assign ppu_valid = EN_S2 ? dshift : arr_shift;
    assign cw_clr    = EN_S2 ? cap : tile_clr;
    assign ppu_relu  = lrelu;
    assign ppu_raw   = lraw;

    // ---------------------------------------------------------------- Project 1 mode latch
    generate
        if (MP_IMPL != 0) begin : g_mpcfg
            reg [1:0] r_prec, r_oprec;
            always @(posedge clk) begin
                if (rst) begin
                    r_prec  <= 2'b00;
                    r_oprec <= 2'b00;
                end else if (state == S_IDLE && start) begin
                    r_prec  <= prec;
                    r_oprec <= out_prec;
                end
            end
            assign run_prec  = r_prec;
            assign run_oprec = r_oprec;
            assign kprec     = r_prec;
        end else begin : g_nompcfg
            assign kprec     = 2'b00;
            assign run_prec  = 2'b00;
            assign run_oprec = 2'b00;
        end
    endgenerate

    // ---------------------------------------------------------------- Project 3 AXK latch
    generate
        if (AXM == `AXM_DRUM_RC) begin : g_axcfg
            reg [1:0] r_axk;
            always @(posedge clk) begin
                if (rst)
                    r_axk <= 2'b00;
                else if (state == S_IDLE && start)
                    r_axk <= axk;
            end
            assign run_axk = r_axk;
        end else begin : g_noaxcfg
            assign run_axk = 2'b00;
        end
    endgenerate

    // ---------------------------------------------------------------- performance counters
    always @(posedge clk) begin
        if (rst) begin
            perf_cycles <= 32'd0;
            perf_mac    <= 32'd0;
            perf_stalls <= 32'd0;
        end else if (state == S_IDLE) begin
            if (start) begin
                perf_cycles <= 32'd0;
                perf_mac    <= 32'd0;
                perf_stalls <= 32'd0;
            end
        end else begin
            perf_cycles <= perf_cycles + 32'd1;
            if (state == S_STREAM)
                perf_mac <= perf_mac + {16'd0, mn_t};
            if (state != S_STREAM && state != S_FLUSH)
                perf_stalls <= perf_stalls + 32'd1;
        end
    end
endmodule
`default_nettype wire
