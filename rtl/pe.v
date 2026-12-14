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
//
// EN_DBUF (stretch goal S2, default 0 = Project B): a second 32-bit register per PE, the drain
// shadow. cap copies the finished accumulator into it (acc itself is then cleared by the next
// tile's clr); dshift moves the shadows up one row per cycle while the next tile computes in acc.
// clr does not touch the shadow: it belongs to the previous tile. With EN_DBUF = 0 the shadow
// does not exist and sh_out is 0.
//
// MP_IMPL (Project 1, MIXPREC_PLAN.md section 2.2; default 0 = NONE = Project B): the multiplier.
// 0 NONE: pe_mul (signed 8 x 8; prec is ignored). 1 MUX: rtl/mp/pe_mul_mux. 2 BRICK:
// rtl/mp/pe_mul_brick. MUX and BRICK take prec (P8 / P4 / P2, latched by the controller at START
// and broadcast) and sum the lane products of one operand byte into the same 16-bit product
// register; the accumulator is shared by the lanes (they are partial sums of one dot product).
//
// AXM (Project 3, APPROX_PLAN.md section 2; default 0 = EXACT = Project B): the pe_mul multiplier
// (exact or one of the approximate multipliers). axk is DRUM_RC's k setting, latched at START and
// broadcast; unused otherwise. AXM != 0 needs MP_IMPL = 0 (checked in accel_top).
//
// AX_LOA (Project 3 stretch goal S2; default 0 = Project B's exact adder): the accumulator's low
// AX_LOA bits use a lower-part-OR adder: low = acc_low | p_low (no carries), the carry into the
// upper part is guessed as acc[L-1] & p[L-1], the upper part adds exactly (ml/ax/loa.py). Adding a
// zero product leaves acc unchanged, so the idle cycles stay neutral, as with the exact adder.
module pe #(
    parameter EN_DBUF = 0,
    parameter MP_IMPL = 0,
    parameter AXM     = 0,
    parameter AX_LOA  = 0
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        clr,
    input  wire        shift,
    input  wire [7:0]  a_in,
    input  wire [7:0]  b_in,
    input  wire [31:0] acc_in,
    output reg  [7:0]  a_out,
    output reg  [7:0]  b_out,
    output reg  [31:0] acc,
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire        cap,
    input  wire        dshift,
    input  wire [31:0] sh_in,
    input  wire [1:0]  prec,        // Project 1 lane mode (unused when MP_IMPL = 0)
    input  wire [1:0]  axk,         // Project 3 DRUM_RC k setting (unused unless AXM = DRUM_RC)
    /* verilator lint_on UNUSEDSIGNAL */
    output wire [31:0] sh_out
);
    wire signed [15:0] p;
    reg  signed [15:0] prod;
    wire [31:0] p32 = {{16{prod[15]}}, prod};   // sign-extend the product to 32 bits
    wire [31:0] acc_next;

    generate
        if (AX_LOA == 0) begin : g_add
            assign acc_next = acc + p32;
        end else begin : g_loa
            wire cin = acc[AX_LOA-1] & p32[AX_LOA-1];
            assign acc_next = {acc[31:AX_LOA] + p32[31:AX_LOA] + {{(31-AX_LOA){1'b0}}, cin},
                               acc[AX_LOA-1:0] | p32[AX_LOA-1:0]};
        end
    endgenerate

    generate
        if (MP_IMPL == 0) begin : g_mul8
            pe_mul #(.AXM(AXM)) u_mul (
                .a   (a_in),
                .b   (b_in),
                .axk (axk),
                .p   (p)
            );
        end else if (MP_IMPL == 1) begin : g_mux
            pe_mul_mux u_mul (.a(a_in), .b(b_in), .prec(prec), .p(p));
        end else begin : g_brick
            pe_mul_brick u_mul (.a(a_in), .b(b_in), .prec(prec), .p(p));
        end
    endgenerate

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
                acc <= acc_next;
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
