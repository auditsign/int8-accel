`default_nettype none
// pe_mul - signed INT8 x INT8 -> signed INT16 product, purely combinational.
//
// Extension hook: the multiplier lives in its own module so that follow-on projects can swap
// it through a parameter (MP_IMPL in Project 1, AXM in Project 3) without touching pe.v.
// -128 * -128 = 16384 is the largest magnitude and fits in 16 signed bits.
module pe_mul (
    input  wire signed [7:0]  a,
    input  wire signed [7:0]  b,
    output wire signed [15:0] p
);
    // Both operands are signed and the result is 16 bits wide, so they are sign-extended to 16.
    assign p = a * b;
endmodule
`default_nettype wire
