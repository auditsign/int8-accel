`default_nettype none
// pe - output-stationary processing element.
//
// Pipeline (2 stages): the INT8 x INT8 product of this cycle's inputs is registered into a
// 16-bit product register, and added to the 32-bit accumulator one cycle later. So a pair
// (a_in, b_in) presented in cycle t is part of acc from cycle t + 2 on.
// A passes to the right and B passes downward, each through one register (a_out, b_out).
//
// Drain: when shift is high the accumulator loads acc_in (the accumulator of the PE below),
// so results move up one row per cycle and leave at the top of each column.
//
// clr (tile start) zeroes every register, not only the accumulator, so no value from the
// previous tile can survive in the pass or product registers (tile isolation does not depend
// on the feeders' zero-fill).
//
// The INT32 accumulator wraps modulo 2^32 on overflow (two's complement). No legal GEMM can
// overflow: K <= 16384 (16 KiB buffers) gives |acc| <= 16384 * 128 * 128 = 2^28.
module pe (
    input  wire        clk,
    input  wire        rst,
    input  wire        clr,
    input  wire        shift,
    input  wire [7:0]  a_in,
    input  wire [7:0]  b_in,
    input  wire [31:0] acc_in,
    output reg  [7:0]  a_out,
    output reg  [7:0]  b_out,
    output reg  [31:0] acc
);
    wire signed [15:0] p;
    reg  signed [15:0] prod;

    pe_mul u_mul (
        .a (a_in),
        .b (b_in),
        .p (p)
    );

    always @(posedge clk) begin
        if (rst || clr) begin
            a_out <= 8'd0;
            b_out <= 8'd0;
            prod  <= 16'sd0;
            acc   <= 32'd0;
        end else begin
            a_out <= a_in;
            b_out <= b_in;
            prod  <= p;
            if (shift)
                acc <= acc_in;
            else
                acc <= acc + {{16{prod[15]}}, prod};   // sign-extend the product to 32 bits
        end
    end
endmodule
`default_nettype wire
