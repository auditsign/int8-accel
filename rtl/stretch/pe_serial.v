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
// Like pe, the term is registered before the accumulate (2-stage pipeline); clr clears every
// register except the drain shadow.
//
// Result path: the same accumulator handoff and drain interface as pe, so a column of these PEs
// drains like the array's columns (the PE as first committed, in 926b63d, had none):
//   - shift: the accumulator loads acc_in (the accumulator of the PE below) instead of
//     accumulating, so results move up one row per cycle and leave at the top of the column;
//   - EN_DBUF (as pe, default 0): a 32-bit drain shadow; cap copies the finished accumulator into
//     it, dshift moves the shadows up one row per cycle (sh_in from below, sh_out to above) while
//     the next tile computes in acc; clr does not touch it. With EN_DBUF = 0 sh_out is 0.
module pe_serial #(
    parameter EN_DBUF = 0
) (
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
    output reg  [31:0] acc,
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire        shift,
    input  wire [31:0] acc_in,
    input  wire        cap,
    input  wire        dshift,
    input  wire [31:0] sh_in,
    /* verilator lint_on UNUSEDSIGNAL */
    output wire [31:0] sh_out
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
            if (shift)
                acc <= acc_in;
            else
                acc <= (dbl_q ? {acc[30:0], 1'b0} : acc) + {{22{term_q[9]}}, term_q};
        end
    end

    generate
        if (EN_DBUF != 0) begin : g_shadow
            reg [31:0] sh;
            always @(posedge clk) begin
                if (rst)
                    sh <= 32'd0;
                else if (cap)              // only while the drain engine is idle (never with dshift)
                    sh <= acc;
                else if (dshift)
                    sh <= sh_in;
            end
            assign sh_out = sh;
        end else begin : g_noshadow
            assign sh_out = 32'd0;
        end
    endgenerate
endmodule
`default_nettype wire
