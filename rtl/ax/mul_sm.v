`default_nettype none
`include "accel_defines.vh"
// mul_sm - sign-magnitude wrapper of the approximate multipliers (Project 3, docs/ax/cores.md 1).
//
// Keeps pe_mul's interface (signed 8 x 8 in, signed 16 out):
//   1. |a|, |b| as 8-bit unsigned (|-128| = 128)
//   2. the unsigned core selected by AXM; zero rule: a zero operand gives magnitude 0, because the
//      array relies on zero operands being neutral (feeder zero-fill, partial tiles, FLUSH)
//   3. sign = a[7] XOR b[7]; p = sign ? -mag : mag (a magnitude of 0 gives 0, never -0)
// AXM_EXACT_SM and AXM_TRUNC0 are exact area controls (synthesis only): the same wrapper around an
// exact unsigned multiply, and TRUNC's array with t = 0.
// Only the core approximates. For operands 0..128 every core gives mag < 2^15, so the negation
// fits in 16 signed bits (checked on every pair by ml/ax/test_cores.py).
module mul_sm #(
    parameter AXM = `AXM_TRUNC4
) (
    input  wire signed [7:0]  a,
    input  wire signed [7:0]  b,
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire [1:0]         axk,      // DRUM_RC only
    /* verilator lint_on UNUSEDSIGNAL */
    output wire signed [15:0] p
);
    wire [7:0]  ua = a;
    wire [7:0]  ub = b;
    wire [7:0]  ma = ua[7] ? 8'd0 - ua : ua;
    wire [7:0]  mb = ub[7] ? 8'd0 - ub : ub;
    wire        neg = ua[7] ^ ub[7];
    wire [15:0] cp;

    generate
        if (AXM == `AXM_TRUNC4) begin : g_trunc4
            mul_trunc #(.T(4)) u_core (.x(ma), .y(mb), .p(cp));
        end else if (AXM == `AXM_TRUNC6) begin : g_trunc6
            mul_trunc #(.T(6)) u_core (.x(ma), .y(mb), .p(cp));
        end else if (AXM == `AXM_TRUNC8) begin : g_trunc8
            mul_trunc #(.T(8)) u_core (.x(ma), .y(mb), .p(cp));
        end else if (AXM == `AXM_MITCHELL) begin : g_mitchell
            mul_mitchell u_core (.x(ma), .y(mb), .p(cp));
        end else if (AXM == `AXM_DRUM3) begin : g_drum3
            mul_drum #(.K(3)) u_core (.x(ma), .y(mb), .p(cp));
        end else if (AXM == `AXM_DRUM4) begin : g_drum4
            mul_drum #(.K(4)) u_core (.x(ma), .y(mb), .p(cp));
        end else if (AXM == `AXM_DRUM5) begin : g_drum5
            mul_drum #(.K(5)) u_core (.x(ma), .y(mb), .p(cp));
        end else if (AXM == `AXM_DRUM_RC) begin : g_drum_rc
            mul_drum_rc u_core (.x(ma), .y(mb), .axk(axk), .p(cp));
        end else if (AXM == `AXM_EXACT_SM) begin : g_exact_sm
            // area control: this wrapper around an exact unsigned multiply (the product equals a * b),
            // so a core's saving can be measured against the same sign handling
            assign cp = {8'd0, ma} * {8'd0, mb};
        end else if (AXM == `AXM_TRUNC0) begin : g_trunc0
            // area control: TRUNC's row-by-row partial-product array with nothing dropped (exact)
            mul_trunc #(.T(0)) u_core (.x(ma), .y(mb), .p(cp));
        end else begin : g_bad_axm
            unsupported_AXM_for_mul_sm u_stop ();
        end
    endgenerate

    wire [15:0] mag = (ma == 8'd0 || mb == 8'd0) ? 16'd0 : cp;     // zero rule
    assign p = neg ? 16'd0 - mag : mag;
endmodule
`default_nettype wire
