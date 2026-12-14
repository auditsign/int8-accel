`default_nettype none
// Bit-serial PE for stretch goal S2 (MIXPREC_PLAN.md MP8), Stripes-like but walking the WEIGHT
// bits over time. It is a standalone module for the area/cycle comparison: it is not instantiated
// in the accelerator, so no default behaviour changes.
//
// Schedule (the array would stream K once per weight bit plane, MSB plane first):
//   for plane i = b-1 .. 0:  for each k:  acc <- acc' + w_k[i] * a_k * (i == b-1 ? -1 : +1)
// where acc' = 2 * acc on the first k of every plane after the first (dbl = 1), else acc. After the
// last plane acc = sum_k a_k * w_k (two's complement weight: the MSB plane has weight -2^(b-1)).
// Doubling once per plane instead of shifting each term by i keeps the datapath to a 9-bit
// conditional negate and a 32-bit adder (no barrel shifter, no multiplier).
//
// a is signed INT8 in P8 (a_sgn = 1) and unsigned b-bit in P4/P2 (a_sgn = 0, upper bits 0).
// Like pe, the term is registered before the accumulate (2-stage pipeline); clr clears both.
module pe_serial (
    input  wire        clk,
    input  wire        rst,
    input  wire        clr,
    input  wire        a_sgn,       // 1: a is signed INT8 (P8), 0: unsigned (P4, P2)
    input  wire        neg,         // this bit plane is the weight's sign plane (MSB)
    input  wire        dbl,         // first k of a new plane: double the accumulator first
    input  wire [7:0]  a_in,
    input  wire        w_in,        // weight bit of the current plane
    output reg  [7:0]  a_out,
    output reg         w_out,
    output reg  [31:0] acc
);
    wire signed [8:0] a_ext = {a_sgn & a_in[7], a_in};
    wire signed [9:0] term  = !w_in ? 10'sd0 : (neg ? -{a_ext[8], a_ext} : {a_ext[8], a_ext});

    reg signed [9:0] term_q;
    reg              dbl_q;

    always @(posedge clk) begin
        if (rst || clr) begin
            a_out  <= 8'd0;
            w_out  <= 1'b0;
            term_q <= 10'sd0;
            dbl_q  <= 1'b0;
            acc    <= 32'd0;
        end else begin
            a_out  <= a_in;
            w_out  <= w_in;
            term_q <= term;
            dbl_q  <= dbl;
            acc    <= (dbl_q ? {acc[30:0], 1'b0} : acc) + {{22{term_q[9]}}, term_q};
        end
    end
endmodule
`default_nettype wire
