`timescale 1ns/1ps
`default_nettype none
// tb_pe_mul_mp - exhaustive test of the mixed-precision lane multipliers (MIXPREC_PLAN.md MP2).
// IMPL = 1 (pe_mul_mux) or 2 (pe_mul_brick). For every prec in 0..3 and every one of the 65,536
// operand byte pairs (in P4 these are all 2 lanes x 16 x 16 values, in P2 all 4 lanes x 4 x 4),
// the product is dumped; scripts/check_mp_unit.py compares it with ml/mp/int_mp lane semantics
// (prec 3, reserved, must give 0).
module tb_pe_mul_mp;
    parameter IMPL = 1;
    parameter OUTFILE = "build/unit/pe_mul_mp.out";
    reg  [7:0]  a, b;
    reg  [1:0]  prec;
    wire [15:0] p;
    integer i, j, m, fd;

    generate
        if (IMPL == 1) begin : g_mux
            pe_mul_mux dut (.a(a), .b(b), .prec(prec), .p(p));
        end else begin : g_brick
            pe_mul_brick dut (.a(a), .b(b), .prec(prec), .p(p));
        end
    endgenerate

    initial begin
        fd = $fopen(OUTFILE, "w");
        for (m = 0; m < 4; m = m + 1)
            for (i = 0; i < 256; i = i + 1)
                for (j = 0; j < 256; j = j + 1) begin
                    prec = m[1:0];
                    a = i[7:0];
                    b = j[7:0];
                    #1;
                    $fdisplay(fd, "%h", p);
                end
        $fclose(fd);
        $display("tb_pe_mul_mp IMPL=%0d: 4 x 65536 products dumped", IMPL);
        $finish;
    end
endmodule
`default_nettype wire
