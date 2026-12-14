`default_nettype none
// mul_mitchell - Mitchell logarithmic unsigned core, 8 x 8 -> 16 bits (Project 3, docs/ax/cores.md 2).
//
//   k1, k2  leading-one positions (priority encoders)
//   f1, f2  7-bit mantissa fractions: the operand shifted so its leading one sits at bit 7, bits 6..0
//           (exactly (x - 2^k1) << (7 - k1), the plan's x1 in units of 2^-7)
//   s       f1 + f2 with its carry s[7] (s[7] = 1 means x1 + x2 >= 1)
//   mant    {1, s[6:0]}: 1 + x1 + x2 when s[7] = 0, x1 + x2 when s[7] = 1 (both in units of 2^-7)
//   e       k1 + k2 + s[7]
//   p       (mant << e) >> 7, i.e. truncation of the antilogarithm to an integer
// Either operand 0 gives 0.
module mul_mitchell (
    input  wire [7:0]  x,
    input  wire [7:0]  y,
    output wire [15:0] p
);
    // position of the highest set bit (0 for v = 0; the zero case is masked below)
    function [2:0] lead;
        input [7:0] v;
        integer b;
        begin
            lead = 3'd0;
            for (b = 0; b < 8; b = b + 1)
                if (v[b])
                    lead = b[2:0];
        end
    endfunction

    wire [2:0]  k1 = lead(x);
    wire [2:0]  k2 = lead(y);
    // leading one to bit 7; bit 7 itself is the implicit 1 of the mantissa (not used)
    /* verilator lint_off UNUSEDSIGNAL */
    wire [7:0]  xn = x << (3'd7 - k1);
    wire [7:0]  yn = y << (3'd7 - k2);
    /* verilator lint_on UNUSEDSIGNAL */
    wire [7:0]  s  = {1'b0, xn[6:0]} + {1'b0, yn[6:0]};
    wire [7:0]  mant = {1'b1, s[6:0]};
    wire [3:0]  e  = {1'b0, k1} + {1'b0, k2} + {3'd0, s[7]};
    // mant < 2^8 and e <= 15, so mant << e fits in 23 bits; bits 22..7 are the truncated product
    // (bits 6..0 are the fraction that truncation drops)
    /* verilator lint_off UNUSEDSIGNAL */
    wire [22:0] w  = {15'd0, mant} << e;
    /* verilator lint_on UNUSEDSIGNAL */

    assign p = (x == 8'd0 || y == 8'd0) ? 16'd0 : w[22:7];
endmodule
`default_nettype wire
