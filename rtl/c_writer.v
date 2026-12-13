`default_nettype none
// c_writer - writes PPU output rows into the C buffer (row-major [M x N], NB word-interleaved
// banks).
//
// INT8 mode: one row per PPU output, packed 4 per word: NB consecutive words in one cycle.
// RAW mode:  one INT32 per word, so a row of N_ARR values takes 4 beats of NB words; the PPU
//            holds its output until the next row (4 cycles later).
// Consecutive words sit in different banks; the words are rotated by (start word) mod NB.
//
// Writes are word-granular: every word of the row that holds a valid column (< n_t) is written,
// and columns >= n_t inside such a word are written as 0. Tiles start at multiples of N_ARR,
// so a word never mixes two tiles; the zeros land only in the row's padding bytes, which keeps
// the C buffer free of unwritten (X) bytes in 4-state simulation.
module c_writer #(
    parameter N_ARR = 8,
    parameter NB    = N_ARR / 4,
    parameter CBW   = 10
) (
    input  wire                clk,
    input  wire                rst,
    input  wire                clr,          // tile start: cptr <= c_tile_base
    input  wire [15:0]         c_tile_base,  // word address of C[m0][n0]
    input  wire [15:0]         c_stride,     // words per C row
    input  wire                raw,
    input  wire [7:0]          n_t,
    input  wire                in_valid,     // PPU out_valid
    input  wire [N_ARR*32-1:0] in_y,
    output reg  [NB-1:0]       bank_we,
    output reg  [NB*CBW-1:0]   bank_addr,
    output reg  [NB*32-1:0]    bank_wdata
);
    localparam LG = $clog2(NB);
    localparam integer BMI = NB - 1;
    localparam [1:0] BM2 = BMI[1:0];
    localparam integer NBI = NB;
    localparam [15:0] NB16 = NBI[15:0];
    localparam [7:0]  NB8  = NBI[7:0];

    reg  [15:0] cptr;
    reg  [1:0]  beat;
    reg         busy;   // RAW beats 1..3 pending

    always @(posedge clk) begin
        if (rst) begin
            cptr <= 16'd0;
            beat <= 2'd0;
            busy <= 1'b0;
        end else if (clr) begin
            cptr <= c_tile_base;
            beat <= 2'd0;
            busy <= 1'b0;
        end else if (!raw) begin
            if (in_valid)
                cptr <= cptr + c_stride;
        end else begin
            if (in_valid) begin
                beat <= 2'd1;
                busy <= 1'b1;
            end else if (busy) begin
                beat <= beat + 2'd1;
                if (beat == 2'd3) begin
                    busy <= 1'b0;
                    cptr <= cptr + c_stride;
                end
            end
        end
    end

    wire        act    = in_valid || (raw && busy);
    wire [1:0]  cbeat  = in_valid ? 2'd0 : beat;
    wire [15:0] base   = raw ? (cptr + {12'd0, cbeat} * NB16) : cptr;
    wire [1:0]  lo     = base[1:0] & BM2;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [15:0] hi     = base >> LG;
    /* verilator lint_on UNUSEDSIGNAL */

    // Word group g of this beat: data and write enable.
    // sized for the largest NB (4) so a 2-bit group index always fits; unused slots are 0
    wire [4*32-1:0] gdata;
    wire [3:0]      gwe;
    genvar g, b, l;
    generate
        for (g = 0; g < NB; g = g + 1) begin : g_grp
            // INT8: lanes 4g..4g+3 packed little-endian; RAW: lane cbeat*NB + g
            wire [31:0] w8;
            for (l = 0; l < 4; l = l + 1) begin : g_byte
                localparam [7:0] LANE = 4 * g + l;
                assign w8[l*8 +: 8] = (LANE < n_t) ? in_y[(4*g + l)*32 +: 8] : 8'd0;
            end
            localparam [7:0] G8 = g;
            wire [7:0]  rlane = {6'd0, cbeat} * NB8 + G8;
            wire [31:0] w32   = (rlane < n_t) ? in_y[rlane*32 +: 32] : 32'd0;
            localparam [7:0] FIRST = 4 * g;
            assign gdata[g*32 +: 32] = raw ? w32 : w8;
            assign gwe[g]            = act && (raw ? (rlane < n_t) : (FIRST < n_t));
        end
        for (g = NB; g < 4; g = g + 1) begin : g_unused
            assign gdata[g*32 +: 32] = 32'd0;
            assign gwe[g]            = 1'b0;
        end
        // Bank b receives word group (b - lo) mod NB.
        for (b = 0; b < NB; b = b + 1) begin : g_bank
            localparam [1:0] B2 = b;
            localparam [2:0] B3 = b;
            wire [1:0] grp = (B2 - lo) & BM2;
            always @(*) begin
                bank_we[b]               = gwe[grp];
                bank_wdata[b*32 +: 32]   = gdata[grp*32 +: 32];
                bank_addr[b*CBW +: CBW]  = hi[CBW-1:0] + ((B3 < {1'b0, lo}) ? {{(CBW-1){1'b0}}, 1'b1} : {CBW{1'b0}});
            end
        end
    endgenerate
endmodule
`default_nettype wire
