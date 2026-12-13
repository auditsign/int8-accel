`default_nettype none
// feed_b - streams the B tile (row-major [K x N] in NB word-interleaved banks) into the array:
// one N_ARR-byte vector per k-step, unskewed (systolic_array adds the column skew).
//
// k-step k (issued in stream cycle tau = k) needs the NB consecutive words starting at
// ptr = B_BASE + k*nb_row + n0/4. Consecutive words always sit in different banks: bank b reads
// word offset (ptr div NB) + (b < ptr mod NB), and the data is rotated back by ptr mod NB.
// The vector is registered, so B[k][.] is on b_vec in tau = k + 2.
//
// Masking: columns >= n_t (partial tile) and every cycle without an issued k-step give 0, so
// partial tiles and the cycles around the stream contribute nothing to the accumulators.
module feed_b #(
    parameter N_ARR = 8,
    parameter NB    = N_ARR / 4,
    parameter BBW   = 10
) (
    input  wire               clk,
    input  wire               rst,
    input  wire               clr,      // tile start: ptr <= bbase, vector <= 0
    input  wire [15:0]        bbase,    // word address of B[0][n0]
    input  wire [15:0]        nb_row,   // words per B row, ceil(N / 4)
    input  wire               issue,    // STREAM cycle: fetch the next k-step
    input  wire [7:0]         n_t,      // valid columns in the tile, 1..N_ARR
    output reg  [NB-1:0]      bank_en,
    output reg  [NB*BBW-1:0]  bank_addr,
    input  wire [NB*32-1:0]   bank_rdata,
    output reg  [N_ARR*8-1:0] b_vec
);
    localparam LG = $clog2(NB);
    localparam integer BMI = NB - 1;
    localparam [1:0] BM2 = BMI[1:0];

    reg  [15:0] ptr;
    always @(posedge clk) begin
        if (rst)
            ptr <= 16'd0;
        else if (clr)
            ptr <= bbase;
        else if (issue)
            ptr <= ptr + nb_row;
    end

    wire [1:0]  lo  = ptr[1:0] & BM2;      // bank of the first word
    /* verilator lint_off UNUSEDSIGNAL */
    wire [15:0] hi  = ptr >> LG;           // its offset inside the bank (upper bits alias)
    /* verilator lint_on UNUSEDSIGNAL */

    genvar gb, gj;
    generate
        for (gb = 0; gb < NB; gb = gb + 1) begin : g_bank
            localparam [2:0] B3 = gb;
            always @(*) begin
                bank_en[gb] = issue;
                // banks below the first word's bank hold the words of the next bank row
                bank_addr[gb*BBW +: BBW] = hi[BBW-1:0] + ((B3 < {1'b0, lo}) ? {{(BBW-1){1'b0}}, 1'b1} : {BBW{1'b0}});
            end
        end
    endgenerate

    reg       vld_d;
    reg [1:0] lo_d;
    always @(posedge clk) begin
        if (rst || clr) begin
            vld_d <= 1'b0;
            lo_d  <= 2'd0;
        end else begin
            vld_d <= issue;
            lo_d  <= lo;
        end
    end

    generate
        for (gj = 0; gj < N_ARR; gj = gj + 1) begin : g_col
            localparam integer GI = gj / 4;
            localparam integer BY = gj % 4;
            localparam [1:0]   G2 = GI[1:0];
            localparam [7:0]   J8 = gj;
            wire [1:0] bank = (lo_d + G2) & BM2;   // word group GI came from this bank
            always @(posedge clk) begin
                if (rst || clr)
                    b_vec[gj*8 +: 8] <= 8'd0;
                else if (vld_d && J8 < n_t)
                    b_vec[gj*8 +: 8] <= bank_rdata[bank*32 + BY*8 +: 8];
                else
                    b_vec[gj*8 +: 8] <= 8'd0;
            end
        end
    endgenerate
endmodule
`default_nettype wire
