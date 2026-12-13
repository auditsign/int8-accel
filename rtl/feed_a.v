`default_nettype none
// feed_a - streams the A tile (row-major [M x K] in NB word-interleaved banks) into the array,
// one byte per array row per cycle, already skewed by row.
//
// Row i of the tile fetches its word q (bytes 4q..4q+3) at stream cycle tau = 4q + i. The RAM
// returns it one cycle later and it is loaded into the row's 32-bit word register, whose low byte
// is the row's output; the register shifts right by 8 in every other cycle. So byte k of row i
// reaches the array at tau = 2 + k + i: the stagger of the fetches IS the row skew.
//
// Bank conflicts: in cycle tau the fetching rows are i = phi + 4t (phi = tau mod 4, t = 0..NB-1)
// with word q = (tau >> 2) - t, at address rb0 + i*kw + q. Its bank, mod NB, is
// const + t*(4*kw - 1) = const - t, because NB divides 4 (NB = 1, 2, 4): the NB fetches always
// hit NB different banks, for any kw and any base address.
//
// Rows >= m_t never fetch, so they stream zeros. Words past the end of a row are not fetched.
// clr (tile start) zeroes the word registers and the fetch pipeline.
//
// Stretch goal S1 (EN_HWIM2COL = 1, runtime im_en): the A operand is generated from a raw HWC
// feature map replicated in every bank (bank-local word address im_abase + (y*W + x)*Cw + j),
// in (ky, kx, c) order. Row i of the tile is output pixel m0 + i; its word q lives at
//     im_abase + rowbase(m0 + i) + off(q),
// where rowbase walks the output pixels (+Cw, or +IM_ROWJ at the end of an output row) and
// off(q) walks the kernel window (+1, or +IM_KRJ after the last word of a kernel row). Both are
// built from host-computed strides by adders only. rowbase of the tile's N_ARR rows is captured
// during TILE_SETUP, which lasts N_ARR cycles in this mode (wk_step, wk_idx = row); the walker
// restarts at pixel 0 at every N tile (wk_rst). off(q) is computed once for row 0, which fetches
// word q at tau = 4q, and delayed by i cycles for row i (which fetches it at tau = 4q + i).
// Fetch slot t always reads bank t: every bank holds the whole map, so the NB fetches of a cycle
// never conflict, whatever the addresses.
module feed_a #(
    parameter N_ARR       = 8,
    parameter NB          = N_ARR / 4,
    parameter ABW         = 10,
    parameter EN_HWIM2COL = 0
) (
    input  wire               clk,
    input  wire               rst,
    input  wire               cfg_load,   // kw is valid: register the row offsets i*kw
    input  wire [15:0]        kw,         // words per A row, ceil(k_steps / 4)
    input  wire               clr,        // tile start
    input  wire               run,        // STREAM and FLUSH: tau advances, fetches issue
    input  wire [15:0]        rb0,        // word address of the tile's first row
    input  wire [7:0]         m_t,        // valid rows in the tile, 1..N_ARR
    output reg  [NB-1:0]      bank_en,
    output reg  [NB*ABW-1:0]  bank_addr,
    input  wire [NB*32-1:0]   bank_rdata,
    output wire [N_ARR*8-1:0] a_row,
    // S1 hardware im2col (unused when EN_HWIM2COL = 0)
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire               im_en,
    input  wire [15:0]        im_abase,
    input  wire [15:0]        im_cw,
    input  wire [15:0]        im_ow,
    input  wire [15:0]        im_rowj,
    input  wire [15:0]        im_krw,
    input  wire [15:0]        im_krj,
    input  wire               wk_rst,
    input  wire               wk_step,
    input  wire [7:0]         wk_idx
    /* verilator lint_on UNUSEDSIGNAL */
);
    localparam LG = $clog2(NB);
    localparam integer BMI = NB - 1;

    // ---------------------------------------------------------------- row offsets i * kw
    reg [N_ARR*16-1:0] roff;
    genvar gi;
    generate
        for (gi = 0; gi < N_ARR; gi = gi + 1) begin : g_off
            localparam [15:0] GI = gi;
            always @(posedge clk) begin
                if (rst)
                    roff[gi*16 +: 16] <= 16'd0;
                else if (cfg_load)
                    roff[gi*16 +: 16] <= kw * GI;
            end
        end
    endgenerate

    // ---------------------------------------------------------------- stream cycle counter
    reg  [15:0] tau;
    always @(posedge clk) begin
        if (rst || clr)
            tau <= 16'd0;
        else if (run)
            tau <= tau + 16'd1;
    end
    wire [1:0]  phi = tau[1:0];
    wire [13:0] qq  = tau[15:2];

    // ---------------------------------------------------------------- S1: im2col walkers
    // im_row: per-row pixel base (rowbase); im_off: per-row kernel-window offset off(q).
    wire [N_ARR*16-1:0] im_row, im_off;
    generate
        if (EN_HWIM2COL != 0) begin : g_im
            reg [15:0] pw_ox, pw_base;          // pixel walker (output pixel of the next row)
            reg [15:0] kq_u, kq_off;            // kernel-window walker for row 0
            reg [N_ARR*16-1:0] rbase;           // captured row bases
            reg [(N_ARR-1)*16-1:0] dl;          // off delay line: dl[i-1] = kq_off delayed by i
            always @(posedge clk) begin
                if (rst || wk_rst) begin
                    pw_ox <= 16'd0;
                    pw_base <= 16'd0;
                end else if (wk_step) begin
                    if (pw_ox == im_ow - 16'd1) begin
                        pw_ox   <= 16'd0;
                        pw_base <= pw_base + im_rowj;
                    end else begin
                        pw_ox   <= pw_ox + 16'd1;
                        pw_base <= pw_base + im_cw;
                    end
                end
                if (rst || clr) begin
                    kq_u   <= 16'd0;
                    kq_off <= 16'd0;
                end else if (run && phi == 2'd3) begin    // row 0 moves on to word q + 1
                    if (kq_u == im_krw - 16'd1) begin
                        kq_u   <= 16'd0;
                        kq_off <= kq_off + im_krj;
                    end else begin
                        kq_u   <= kq_u + 16'd1;
                        kq_off <= kq_off + 16'd1;
                    end
                end
                if (rst || clr)
                    dl <= {(N_ARR-1)*16{1'b0}};
                else
                    dl <= {dl[(N_ARR-2)*16-1:0], kq_off};
            end
            for (gi = 0; gi < N_ARR; gi = gi + 1) begin : g_rb
                localparam [7:0] GI8 = gi;
                always @(posedge clk) begin
                    if (rst)
                        rbase[gi*16 +: 16] <= 16'd0;
                    else if (wk_step && wk_idx == GI8)
                        rbase[gi*16 +: 16] <= pw_base;
                end
                if (gi == 0) begin : g_o0
                    assign im_off[15:0] = kq_off;
                end else begin : g_on
                    assign im_off[gi*16 +: 16] = dl[(gi-1)*16 +: 16];
                end
            end
            assign im_row = rbase;
        end else begin : g_noim
            assign im_row = {N_ARR*16{1'b0}};
            assign im_off = {N_ARR*16{1'b0}};
        end
    endgenerate
    wire use_im = (EN_HWIM2COL != 0) && im_en;

    // ---------------------------------------------------------------- fetch issue
    // Fetch slot t serves row phi + 4t, word qq - t.
    localparam [1:0] BM2 = BMI[1:0];
    wire [NB-1:0]     vt;        // slot t fetches this cycle
    wire [NB*2-1:0]   bk;        // its bank
    wire [NB*ABW-1:0] wa;        // its address inside the bank
    genvar gt, gb;
    generate
        for (gt = 0; gt < NB; gt = gt + 1) begin : g_fetch
            localparam [4:0]  T4  = 4 * gt;
            localparam [13:0] T14 = gt;
            localparam [1:0]  T2  = gt;
            wire [4:0]  row = {3'd0, phi} + T4;
            wire [13:0] q   = qq - T14;
            wire [15:0] w   = rb0 + roff[row*16 +: 16] + {2'b00, q};
            /* verilator lint_off UNUSEDSIGNAL */
            wire [15:0] wsh = w >> LG;    // bank offset; bits above ABW alias (never addressed)
            wire [15:0] wim = im_abase + im_row[row*16 +: 16] + im_off[row*16 +: 16];
            /* verilator lint_on UNUSEDSIGNAL */
            wire started;                 // word index qq - t is not negative
            if (gt == 0) begin : g_s0
                assign started = 1'b1;
            end else begin : g_sn
                assign started = (qq >= T14);
            end
            assign vt[gt] = run && started && ({2'b00, q} < kw) && (m_t > {3'd0, row});
            assign bk[gt*2 +: 2]    = use_im ? T2 : (w[1:0] & BM2);
            assign wa[gt*ABW +: ABW] = use_im ? wim[ABW-1:0] : wsh[ABW-1:0];
        end
        // Bank b takes the (unique) valid slot that maps to it.
        for (gb = 0; gb < NB; gb = gb + 1) begin : g_bank
            localparam [1:0] B2 = gb;
            integer t;
            always @(*) begin
                bank_en[gb] = 1'b0;
                bank_addr[gb*ABW +: ABW] = {ABW{1'b0}};
                for (t = 0; t < NB; t = t + 1) begin
                    if (vt[t] && bk[t*2 +: 2] == B2) begin
                        bank_en[gb] = 1'b1;
                        bank_addr[gb*ABW +: ABW] = wa[t*ABW +: ABW];
                    end
                end
            end
        end
    endgenerate

    // ---------------------------------------------------------------- data return
    reg [NB-1:0]   vt_d;
    reg [NB*2-1:0] bk_d;
    reg [1:0]      phi_d;
    always @(posedge clk) begin
        if (rst || clr) begin
            vt_d  <= {NB{1'b0}};
            bk_d  <= {NB*2{1'b0}};
            phi_d <= 2'd0;
        end else begin
            vt_d  <= vt;
            bk_d  <= bk;
            phi_d <= phi;
        end
    end

    generate
        for (gi = 0; gi < N_ARR; gi = gi + 1) begin : g_row
            localparam integer T  = gi / 4;
            localparam integer PHI = gi % 4;
            localparam [1:0]   PH = PHI[1:0];
            reg [31:0] wr;
            always @(posedge clk) begin
                if (rst || clr)
                    wr <= 32'd0;
                else if (phi_d == PH && vt_d[T])
                    wr <= bank_rdata[bk_d[T*2 +: 2]*32 +: 32];
                else
                    wr <= {8'd0, wr[31:8]};
            end
            assign a_row[gi*8 +: 8] = wr[7:0];
        end
    endgenerate
endmodule
`default_nettype wire
