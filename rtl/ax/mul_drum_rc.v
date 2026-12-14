`default_nettype none
// mul_drum_rc - runtime-configurable DRUM unsigned core, 8 x 8 -> 16 bits (Project 3,
// docs/ax/cores.md 2). One datapath; k comes from AXK (MODE[7:6], latched at START):
//   00 -> k = 8 (exact), 01 -> 5, 10 -> 4, 11 -> 3
// Each operand is conditioned by masking: with w its bit length and t = w - k when w > k,
//   x' = (x AND NOT (2^t - 1)) OR 2^t        (= ((x >> t) | 1) << t, DRUMk's operand)
// and x' = x when w <= k. One exact 8 x 8 multiplier then forms x' * y'. With k = 8, w <= 8 always
// holds, so x' = x and the product is exact. x' <= 255, so the multiplier stays 8 x 8.
// The masks depend on the mode, the multiplier does not: there is one datapath, not four units.
module mul_drum_rc (
    input  wire [7:0]  x,
    input  wire [7:0]  y,
    input  wire [1:0]  axk,
    output wire [15:0] p
);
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

    wire [3:0] k  = (axk == 2'b00) ? 4'd8 : (axk == 2'b01) ? 4'd5 : (axk == 2'b10) ? 4'd4 : 4'd3;

    wire [3:0] wx = blen(x);
    wire [3:0] wy = blen(y);
    wire       cx = wx > k;
    wire       cy = wy > k;
    wire [3:0] tx = cx ? wx - k : 4'd0;             // 0..5
    wire [3:0] ty = cy ? wy - k : 4'd0;
    wire [7:0] bx = 8'd1 << tx;                     // 2^t
    wire [7:0] by = 8'd1 << ty;
    wire [7:0] xc = cx ? ((x & ~(bx - 8'd1)) | bx) : x;
    wire [7:0] yc = cy ? ((y & ~(by - 8'd1)) | by) : y;

    assign p = xc * yc;
endmodule
`default_nettype wire
