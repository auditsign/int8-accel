`default_nettype none
// Synthesis wrapper for the bit-serial PE of stretch goal S2 (rtl/stretch/pe_serial.v), built like
// syn/pe_wrap.v for NONE / MUX / BRICK: every PE input is registered here and every PE output is a
// register inside the PE, including the drain chain (shift, acc_in), exactly as pe_wrap. EN_DBUF
// stays 0, as in pe_wrap. (The wrapper of 926b63d had no drain chain; scripts/mp_stretch_s2.py
// rebuilds that lower-bound row from 926b63d's own sources.)
module pe_serial_wrap (
    input  wire        clk,
    input  wire        rst,
    input  wire        clr,
    input  wire        shift,
    input  wire        a_sgn,
    input  wire        neg,
    input  wire        dbl,
    input  wire [7:0]  a_in,
    input  wire        w_in,
    input  wire [31:0] acc_in,
    output wire [7:0]  a_out,
    output wire        w_out,
    output wire [31:0] acc
);
    reg        rst_q, clr_q, shift_q, a_sgn_q, neg_q, dbl_q, w_q;
    reg [7:0]  a_q;
    reg [31:0] acc_in_q;

    always @(posedge clk) begin
        rst_q    <= rst;
        clr_q    <= clr;
        shift_q  <= shift;
        a_sgn_q  <= a_sgn;
        neg_q    <= neg;
        dbl_q    <= dbl;
        a_q      <= a_in;
        w_q      <= w_in;
        acc_in_q <= acc_in;
    end

    /* verilator lint_off PINCONNECTEMPTY */
    pe_serial #(.EN_DBUF(0)) u_pe (
        .clk(clk), .rst(rst_q), .clr(clr_q), .a_sgn(a_sgn_q), .neg(neg_q), .dbl(dbl_q),
        .a_in(a_q), .w_in(w_q), .a_out(a_out), .w_out(w_out), .acc(acc),
        .shift(shift_q), .acc_in(acc_in_q), .cap(1'b0), .dshift(1'b0), .sh_in(32'd0), .sh_out()
    );
    /* verilator lint_on PINCONNECTEMPTY */
endmodule
`default_nettype wire
