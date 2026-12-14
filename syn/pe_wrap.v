`default_nettype none
// Synthesis wrapper for one PE alone (MIXPREC_PLAN.md MP6): every PE input is registered here and
// every PE output is a register inside the PE, so all paths nextpnr measures are register to
// register, from the operand registers through the multiplier (NONE, MUX or BRICK) into the
// product register, and through the accumulator adder. PREC is a register too, as in the array
// (latched at START and held for the whole GEMM). EN_DBUF stays 0 (Project B default PE).
// Project 3 (AX6): AXM selects the multiplier; AXK (DRUM_RC's k) is a register like PREC.
module pe_wrap #(
    parameter MP_IMPL = 0,
    parameter AXM     = 0,
    parameter AX_LOA  = 0          // Project 3 S2: LOA accumulator low bits (0 = exact adder)
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        clr,
    input  wire        shift,
    input  wire [1:0]  prec,
    input  wire [1:0]  axk,
    input  wire [7:0]  a_in,
    input  wire [7:0]  b_in,
    input  wire [31:0] acc_in,
    output wire [7:0]  a_out,
    output wire [7:0]  b_out,
    output wire [31:0] acc
);
    reg        rst_q, clr_q, shift_q;
    reg [1:0]  prec_q, axk_q;
    reg [7:0]  a_q, b_q;
    reg [31:0] acc_in_q;

    always @(posedge clk) begin
        rst_q    <= rst;
        clr_q    <= clr;
        shift_q  <= shift;
        prec_q   <= prec;
        axk_q    <= axk;
        a_q      <= a_in;
        b_q      <= b_in;
        acc_in_q <= acc_in;
    end

    /* verilator lint_off PINCONNECTEMPTY */
    pe #(.EN_DBUF(0), .MP_IMPL(MP_IMPL), .AXM(AXM), .AX_LOA(AX_LOA)) u_pe (
        .clk(clk), .rst(rst_q), .clr(clr_q), .shift(shift_q),
        .a_in(a_q), .b_in(b_q), .acc_in(acc_in_q),
        .a_out(a_out), .b_out(b_out), .acc(acc),
        .cap(1'b0), .dshift(1'b0), .sh_in(32'd0), .prec(prec_q), .axk(axk_q), .sh_out()
    );
    /* verilator lint_on PINCONNECTEMPTY */
endmodule
`default_nettype wire
