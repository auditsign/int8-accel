`default_nettype none
// pe_mul - signed INT8 x INT8 -> signed INT16 product, purely combinational.
//
// Extension hook: the multiplier lives in its own module so that follow-on projects can swap
// it through a parameter (MP_IMPL in Project 1, AXM in Project 3) without touching pe.v.
// -128 * -128 = 16384 is the largest magnitude and fits in 16 signed bits.
//
// AXM (Project 3, APPROX_PLAN.md section 2; default 0 = EXACT = Project B): 0 keeps the exact
// product below. 1..8 select an approximate multiplier, TRUNC4, TRUNC6, TRUNC8, MITCHELL, DRUM3,
// DRUM4, DRUM5 or DRUM_RC (codes in accel_defines.vh), through the sign-magnitude wrapper
// rtl/ax/mul_sm.v (exact sign handling around an unsigned approximate core). 9 (EXACT_SM) and 10
// (TRUNC0) are exact area controls through the same wrapper, for the PE synthesis only. axk is DRUM_RC's k
// setting (MODE[7:6], latched at START); every other AXM ignores it.
module pe_mul #(
    parameter AXM = 0
) (
    input  wire signed [7:0]  a,
    input  wire signed [7:0]  b,
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire [1:0]         axk,
    /* verilator lint_on UNUSEDSIGNAL */
    output wire signed [15:0] p
);
    generate
        if (AXM == 0) begin : g_exact
            // Both operands are signed and the result is 16 bits wide, so they are sign-extended to 16.
            assign p = a * b;
        end else begin : g_ax
            mul_sm #(.AXM(AXM)) u_ax (.a(a), .b(b), .axk(axk), .p(p));
        end
    endgenerate
endmodule
`default_nettype wire
