`default_nettype none
// pe_mul_mux - mixed-precision lane multiplier, MP_IMPL = MUX (MIXPREC_PLAN.md section 2.2).
//
// One operand byte carries one INT8 pair (P8), two 4-bit pairs (P4) or four 2-bit pairs (P2).
// Lane j sits in bits [j*w + w - 1 : j*w] of both bytes (w = 4 or 2). A (activation) lanes are
// unsigned in P4 and P2, B (weight) lanes are always signed (section 2.1). The lanes of one byte
// are partial sums of the same dot product, so their products are summed here and the PE's
// single 16-bit product register and INT32 accumulator serve every mode.
//
// Structure: three separate multiplier groups, selected by prec:
//   P8 (00): one signed 8 x 8
//   P4 (01): two unsigned 4 x signed 4, summed
//   P2 (10): four unsigned 2 x signed 2, summed
//   11 (reserved): 0 (the controller also forces the GEMM's C output to zero and sets STATUS.ERR)
//
// Product width, worst case per mode (|p| bounds):
//   P8: 128 * 128 = 16384;  P4: 2 * 15 * 8 = 240;  P2: 4 * 3 * 2 = 24
// all below 2^15, so the 16-bit signed product register of Project B is enough (checked below).
module pe_mul_mux (
    input  wire [7:0]         a,
    input  wire [7:0]         b,
    input  wire [1:0]         prec,
    output reg  signed [15:0] p
);
    localparam integer MAX_P8 = 128 * 128;
    localparam integer MAX_P4 = 2 * 15 * 8;
    localparam integer MAX_P2 = 4 * 3 * 2;
    generate
        if (MAX_P8 > 32767 || MAX_P4 > 32767 || MAX_P2 > 32767) begin : g_bad_width
            product_exceeds_16_bit_register u_stop ();
        end
    endgenerate

    // P8: signed 8 x 8
    wire signed [15:0] p8 = $signed(a) * $signed(b);

    // P4: lane products u4 x s4 in [-120, 105] (9 bits); the A lane gets a zero sign bit
    wire signed [8:0]  l4_0 = $signed({1'b0, a[3:0]}) * $signed(b[3:0]);
    wire signed [8:0]  l4_1 = $signed({1'b0, a[7:4]}) * $signed(b[7:4]);
    wire signed [9:0]  p4   = {l4_0[8], l4_0} + {l4_1[8], l4_1};   // [-240, 210]

    // P2: lane products u2 x s2 in [-6, 3] (4 bits)
    wire signed [3:0]  l2_0 = $signed({1'b0, a[1:0]}) * $signed(b[1:0]);
    wire signed [3:0]  l2_1 = $signed({1'b0, a[3:2]}) * $signed(b[3:2]);
    wire signed [3:0]  l2_2 = $signed({1'b0, a[5:4]}) * $signed(b[5:4]);
    wire signed [3:0]  l2_3 = $signed({1'b0, a[7:6]}) * $signed(b[7:6]);
    wire signed [6:0]  p2   = ({{3{l2_0[3]}}, l2_0} + {{3{l2_1[3]}}, l2_1})
                            + ({{3{l2_2[3]}}, l2_2} + {{3{l2_3[3]}}, l2_3});   // [-24, 12]

    always @(*) begin
        case (prec)
            2'b00:   p = p8;
            2'b01:   p = {{6{p4[9]}}, p4};
            2'b10:   p = {{9{p2[6]}}, p2};
            default: p = 16'sd0;
        endcase
    end
endmodule
`default_nettype wire
