`default_nettype none
// Synthesis wrapper for the bit-serial PE of stretch goal S2 (rtl/stretch/pe_serial.v), built like
// syn/pe_wrap.v: every input registered, every output a register inside the PE.
module pe_serial_wrap (
    input  wire        clk,
    input  wire        rst,
    input  wire        clr,
    input  wire        a_sgn,
    input  wire        neg,
    input  wire        dbl,
    input  wire [7:0]  a_in,
    input  wire        w_in,
    output wire [7:0]  a_out,
    output wire        w_out,
    output wire [31:0] acc
);
    reg       rst_q, clr_q, a_sgn_q, neg_q, dbl_q, w_q;
    reg [7:0] a_q;

    always @(posedge clk) begin
        rst_q   <= rst;
        clr_q   <= clr;
        a_sgn_q <= a_sgn;
        neg_q   <= neg;
        dbl_q   <= dbl;
        a_q     <= a_in;
        w_q     <= w_in;
    end

    pe_serial u_pe (
        .clk(clk), .rst(rst_q), .clr(clr_q), .a_sgn(a_sgn_q), .neg(neg_q), .dbl(dbl_q),
        .a_in(a_q), .w_in(w_q), .a_out(a_out), .w_out(w_out), .acc(acc)
    );
endmodule
`default_nettype wire
