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
module feed_a #(
    parameter N_ARR = 8,
    parameter NB    = N_ARR / 4,
    parameter ABW   = 10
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
    output wire [N_ARR*8-1:0] a_row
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
            wire [4:0]  row = {3'd0, phi} + T4;
            wire [13:0] q   = qq - T14;
            wire [15:0] w   = rb0 + roff[row*16 +: 16] + {2'b00, q};
            /* verilator lint_off UNUSEDSIGNAL */
            wire [15:0] wsh = w >> LG;    // bank offset; bits above ABW alias (never addressed)
            /* verilator lint_on UNUSEDSIGNAL */
            wire started;                 // word index qq - t is not negative
            if (gt == 0) begin : g_s0
                assign started = 1'b1;
            end else begin : g_sn
                assign started = (qq >= T14);
            end
            assign vt[gt] = run && started && ({2'b00, q} < kw) && (m_t > {3'd0, row});
            assign bk[gt*2 +: 2]    = w[1:0] & BM2;
            assign wa[gt*ABW +: ABW] = wsh[ABW-1:0];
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
