`default_nettype none
// ws_pe - weight-stationary processing element (stretch goal S4, DATAFLOW = 1).
//
// The weight w is loaded by shifting it down the column (wload: w <= w_in, the w of the PE
// above) and then stays fixed for a whole stream of A rows. During a stream a passes right and
// the partial sum passes down, two stages per PE: prod = a_in * w is registered, then
// psum_out = psum_in + prod. Every PE adds the same two cycles, so the partial sum from the PE
// above (whose a arrived one cycle earlier, see the row skew in ws_array.v) reaches psum_in in
// the cycle this PE's product is ready.
//
// clr (k-tile start) zeroes the a, product and partial-sum registers, not w. The partial sum is
// INT32 and wraps modulo 2^32, like the output-stationary accumulator.
module ws_pe (
    input  wire        clk,
    input  wire        rst,
    input  wire        clr,
    input  wire        wload,
    input  wire [7:0]  w_in,
    output reg  [7:0]  w,
    input  wire [7:0]  a_in,
    output reg  [7:0]  a_out,
    input  wire [31:0] psum_in,
    output reg  [31:0] psum_out
);
    wire signed [15:0] p;
    reg  signed [15:0] prod;

    pe_mul u_mul (                  // exact (AXM = 0): Project 3 needs DATAFLOW = 0 (accel_top)
        .a   (a_in),
        .b   (w),
        .axk (2'b00),
        .p   (p)
    );

    always @(posedge clk) begin
        if (rst)
            w <= 8'd0;
        else if (wload)
            w <= w_in;
    end

    always @(posedge clk) begin
        if (rst || clr) begin
            a_out    <= 8'd0;
            prod     <= 16'sd0;
            psum_out <= 32'd0;
        end else begin
            a_out    <= a_in;
            prod     <= p;
            psum_out <= psum_in + {{16{prod[15]}}, prod};   // sign-extend the product
        end
    end
endmodule
`default_nettype wire
