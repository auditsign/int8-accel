`default_nettype none
// ws_controller - GEMM sequencer for the weight-stationary dataflow (stretch goal S4,
// DATAFLOW = 1). Same registers, buffers, PPU and C writer as the output-stationary design.
//
// Loop order: N tiles of N_ARR columns (outer), chunks of up to ACC_ROWS output rows, K tiles of
// N_ARR rows. Each K tile loads B[k0 .. k0+N_ARR-1][n0 ..] into the PEs and streams every A row
// of the chunk through them, one row per cycle; ws_acc adds the partial sums into the chunk's
// accumulator RAMs. After the last K tile the chunk drains through the PPU into C.
//
// States and durations (cycles; exact, mirrored by model/cycle_model.gemm_perf_ws):
//   IDLE         wait for START
//   LOAD_PARAMS  2*n_t + 1      as in the output-stationary controller
//   WSET         1              clr: feeders (B at B[k0][n0], A at A[m0][k0]), array, ws_acc
//   WLOAD        N_ARR + 2      issue the k_t valid B rows; shift N_ARR rows into the PEs
//                               (feed_b data lags its issue by 2 cycles)
//   STREAM       mc             one A row per cycle (mc = rows in the chunk)
//   FLUSH        2*N_ARR + 2    until the last row's sum is written in column N_ARR-1
//   DRAIN        r*mc + PPU_STAGES + 1  (r = 1 INT8, 4 RAW): one accumulator row per cycle
//                               (RAW: per 4 cycles) into the PPU, RAM read latency 1
//   NEXT         1              next chunk, next N tile, or finish
//   DONE         1
// PERF_MAC_ACTIVE adds k_t*n_t per STREAM cycle (M*N*K in total). PERF_STALLS counts every
// cycle outside STREAM and FLUSH, as in the output-stationary controller.
module ws_controller #(
    parameter N_ARR      = 8,
    parameter PPU_STAGES = 3,
    parameter PBW        = 9,
    parameter LANE_W     = (N_ARR > 1) ? $clog2(N_ARR) : 1,
    parameter ACC_ROWS   = 1024,
    parameter RW         = (ACC_ROWS > 1) ? $clog2(ACC_ROWS) : 1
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
    // P buffer and PPU parameter port
    output wire              p_en,
    output wire [PBW-1:0]    p_addr,
    input  wire [31:0]       p_rdata,
    output reg               prm_we,
    output wire [LANE_W-1:0] prm_lane,
    output wire              prm_sel,
    output wire [31:0]       prm_data,
    // B feeder (weights)
    output wire              fb_clr,
    output wire [15:0]       fb_base,
    output wire              fb_issue,
    output wire [15:0]       nb_row,
    output reg  [7:0]        n_t,
    // A feeder (one row segment per issue)
    output wire              fa_clr,
    output wire [15:0]       fa_base,
    output wire              fa_issue,
    output wire [15:0]       kw,
    output reg  [7:0]        k_t,
    // array and accumulators
    output wire              arr_clr,
    output wire              wload,
    output reg               acc_first,
    output wire              drain_re,
    output wire [RW-1:0]     drain_row,
    // PPU and C writer
    output reg               ppu_valid,
    output wire              ppu_relu,
    output wire              ppu_raw,
    output wire              cw_clr,
    output reg  [15:0]       c_tptr,
    output wire [15:0]       c_stride
);
    localparam [3:0] S_IDLE = 4'd0, S_LOAD = 4'd1, S_WSET = 4'd2, S_WLOAD = 4'd3, S_STREAM = 4'd4,
                     S_FLUSH = 4'd5, S_DRAIN = 4'd6, S_NEXT = 4'd7, S_DONE = 4'd8;
    localparam LOG2N = $clog2(N_ARR);
    localparam LOG2R = $clog2(ACC_ROWS);
    localparam integer NI  = N_ARR;
    localparam integer NBI = N_ARR / 4;
    localparam integer PSI = PPU_STAGES;
    localparam integer RI  = ACC_ROWS;
    localparam [15:0] N16  = NI[15:0];
    localparam [15:0] NB16 = NBI[15:0];
    localparam [15:0] PS16 = PSI[15:0];
    localparam [15:0] R16  = RI[15:0];

    reg [3:0]  state;
    reg [15:0] lm, ln, lk, la, lc, lp;
    reg        lrelu, lraw;
    reg [15:0] m0, n0, k0, c_col, cnt, mc, bk_off, mn;
    reg [15:0] a_tptr, b_tptr;

    assign kw       = (lk + 16'd3) >> 2;
    assign nb_row   = (ln + 16'd3) >> 2;
    assign c_stride = lraw ? ln : nb_row;

    function [7:0] tile_len;
        input [15:0] rem;
        tile_len = (rem >= N16) ? N16[7:0] : rem[7:0];
    endfunction
    function [15:0] chunk_len;
        input [15:0] rem;
        chunk_len = (rem >= R16) ? R16 : rem;
    endfunction

    wire [15:0] m_next   = m0 + R16;
    wire [15:0] n_next   = n0 + N16;
    wire [15:0] k_next   = k0 + N16;
    wire        more_m   = m_next < lm;
    wire        more_n   = n_next < ln;
    wire        more_k   = k_next < lk;
    wire [15:0] col_step = lraw ? N16 : NB16;
    wire [15:0] nt16     = {8'd0, n_t};
    wire [15:0] kt16     = {8'd0, k_t};
    wire [15:0] drain_last = (lraw ? {mc[13:0], 2'b00} : mc) + PS16;
    wire        zero_dim = (dim_m == 16'd0) || (dim_n == 16'd0) || (dim_k == 16'd0);

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE;
            lm <= 16'd0; ln <= 16'd0; lk <= 16'd0; la <= 16'd0; lc <= 16'd0; lp <= 16'd0;
            lrelu <= 1'b0; lraw <= 1'b0;
            m0 <= 16'd0; n0 <= 16'd0; k0 <= 16'd0; c_col <= 16'd0; cnt <= 16'd0;
            mc <= 16'd0; bk_off <= 16'd0; mn <= 16'd0;
            n_t <= 8'd0; k_t <= 8'd0; acc_first <= 1'b0;
            a_tptr <= 16'd0; b_tptr <= 16'd0; c_tptr <= 16'd0;
        end else begin
            case (state)
                S_IDLE: if (start) begin
                    lm <= dim_m; ln <= dim_n; lk <= dim_k;
                    la <= a_base; lc <= c_base; lp <= p_base;
                    lrelu <= relu; lraw <= raw;
                    m0 <= 16'd0; n0 <= 16'd0; k0 <= 16'd0; c_col <= 16'd0; cnt <= 16'd0;
                    a_tptr <= a_base; b_tptr <= b_base; c_tptr <= c_base;
                    n_t <= tile_len(dim_n);
                    state <= zero_dim ? S_DONE : S_LOAD;
                end
                S_LOAD: begin
                    if (cnt == {nt16[14:0], 1'b0}) begin       // the last parameter word is back
                        cnt    <= 16'd0;
                        mc     <= chunk_len(lm - m0);
                        k0     <= 16'd0;
                        bk_off <= 16'd0;
                        state  <= S_WSET;
                    end else
                        cnt <= cnt + 16'd1;
                end
                S_WSET: begin
                    k_t       <= tile_len(lk - k0);
                    acc_first <= (k0 == 16'd0);
                    cnt       <= 16'd0;
                    state     <= S_WLOAD;
                end
                S_WLOAD: begin
                    mn <= kt16 * nt16;
                    if (cnt == N16 + 16'd1) begin
                        cnt   <= 16'd0;
                        state <= S_STREAM;
                    end else
                        cnt <= cnt + 16'd1;
                end
                S_STREAM: begin
                    if (cnt == mc - 16'd1) begin
                        cnt   <= 16'd0;
                        state <= S_FLUSH;
                    end else
                        cnt <= cnt + 16'd1;
                end
                S_FLUSH: begin
                    if (cnt == {N16[14:0], 1'b0} + 16'd1) begin
                        cnt <= 16'd0;
                        if (more_k) begin
                            k0     <= k_next;
                            bk_off <= bk_off + (nb_row << LOG2N);
                            state  <= S_WSET;
                        end else
                            state  <= S_DRAIN;
                    end else
                        cnt <= cnt + 16'd1;
                end
                S_DRAIN: begin
                    if (cnt == drain_last) begin
                        cnt   <= 16'd0;
                        state <= S_NEXT;
                    end else
                        cnt <= cnt + 16'd1;
                end
                S_NEXT: begin
                    if (more_m) begin
                        m0     <= m_next;
                        mc     <= chunk_len(lm - m_next);
                        k0     <= 16'd0;
                        bk_off <= 16'd0;
                        a_tptr <= a_tptr + (kw << LOG2R);
                        c_tptr <= c_tptr + (c_stride << LOG2R);
                        state  <= S_WSET;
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
                        state  <= S_DONE;
                end
                default: state <= S_IDLE;   // S_DONE
            endcase
        end
    end

    assign busy       = (state != S_IDLE);
    assign done_pulse = (state == S_DONE);

    // ---------------------------------------------------------------- LOAD_PARAMS (as controller.v)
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

    // ---------------------------------------------------------------- feeders and array
    // B rows k0 + k_t .. k0 + N_ARR-1 (past K) are not issued, so feed_b gives zero weights there.
    assign fb_clr   = (state == S_WSET);
    assign fb_base  = b_tptr + bk_off;
    assign fb_issue = (state == S_WLOAD) && (cnt < kt16);
    assign fa_clr   = (state == S_WSET);
    assign fa_base  = a_tptr + {2'b00, k0[15:2]};       // k0 is a multiple of N_ARR (of 4)
    assign fa_issue = (state == S_STREAM);
    assign arr_clr  = (state == S_WSET);
    reg [1:0] wq;                                       // feed_b data lags its issue by 2 cycles
    always @(posedge clk) begin
        if (rst)
            wq <= 2'b00;
        else
            wq <= {wq[0], (state == S_WLOAD) && (cnt < N16)};
    end
    assign wload = wq[1];

    // ---------------------------------------------------------------- DRAIN
    // INT8: rows are read in cycles 0..mc-1; RAW: in cycles 0, 4, .., 4*(mc-1). The PPU gets each
    // row one cycle after its read (RAM latency); the C writer starts the chunk in cycle 0.
    wire dsel   = lraw ? ((cnt[1:0] == 2'd0) && ({2'b00, cnt[15:2]} < mc)) : (cnt < mc);
    assign drain_re  = (state == S_DRAIN) && dsel;
    assign drain_row = lraw ? cnt[RW+1:2] : cnt[RW-1:0];
    always @(posedge clk) begin
        if (rst)
            ppu_valid <= 1'b0;
        else
            ppu_valid <= drain_re;
    end
    assign cw_clr   = (state == S_DRAIN) && (cnt == 16'd0);
    assign ppu_relu = lrelu;
    assign ppu_raw  = lraw;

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
                perf_mac <= perf_mac + {16'd0, mn};
            if (state != S_STREAM && state != S_FLUSH)
                perf_stalls <= perf_stalls + 32'd1;
        end
    end
endmodule
`default_nettype wire
