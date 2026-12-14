`default_nettype none
// mul_drum - DRUMk unsigned approximate core, 8 x 8 -> 16 bits (Project 3, docs/ax/cores.md 2;
// Hashemi, Bahar and Reda, ICCAD 2015).
//
// Per operand: w = bit length; if w > K the t = w - K bits below the K-bit segment that starts at
// the leading one are dropped, and the segment's lowest bit is forced to 1 (the unbiasing step):
// m = (x >> t) | 1. Operands of K bits or fewer pass through (t = 0, m = x).
// Product: the K x K exact product m_x * m_y, shifted left by t_x + t_y.
// This is the DRUM datapath (leading-one detector, segment extraction, small multiplier, shifter):
// the K x K multiplier is what makes the core cheaper than an 8 x 8 multiplier.
module mul_drum #(
    parameter K = 4
) (
    input  wire [7:0]  x,
    input  wire [7:0]  y,
    output wire [15:0] p
);
    generate
        if (K < 3 || K > 5) begin : g_bad_k
            unsupported_DRUM_K_must_be_3_4_or_5 u_stop ();
        end
    endgenerate

    // bit length: position of the highest set bit + 1, 0 for v = 0
    function [3:0] blen;
        input [7:0] v;
        integer b;
        begin
            blen = 4'd0;
            for (b = 0; b < 8; b = b + 1)
                if (v[b])
                    blen = b[3:0] + 4'd1;
        end
    endfunction

    localparam [3:0] KW = K;

    wire [3:0]   wx = blen(x);
    wire [3:0]   wy = blen(y);
    wire         cx = wx > KW;                      // operand wider than K: truncate and unbias
    wire         cy = wy > KW;
    wire [3:0]   tx = cx ? wx - KW : 4'd0;          // dropped bits, 0..8-K
    wire [3:0]   ty = cy ? wy - KW : 4'd0;
    // the K-bit segment; bits K..7 are 0 after the shift (not used)
    /* verilator lint_off UNUSEDSIGNAL */
    wire [7:0]   sx = x >> tx;
    wire [7:0]   sy = y >> ty;
    /* verilator lint_on UNUSEDSIGNAL */
    wire [K-1:0] mx = sx[K-1:0] | {{(K-1){1'b0}}, cx};
    wire [K-1:0] my = sy[K-1:0] | {{(K-1){1'b0}}, cy};
    wire [2*K-1:0] pm = mx * my;                    // K x K exact
    // pm < 2^(2K) and tx + ty <= 2(8 - K), so the shifted product fits in 16 bits
    wire [15:0]  pw = {{(16-2*K){1'b0}}, pm};

    assign p = pw << (tx + ty);
endmodule
`default_nettype wire
