`timescale 1ns/1ps
`default_nettype none
// tb_pe_mul_ax - exhaustive test of pe_mul with AXM (APPROX_PLAN.md AX2): every one of the 65,536
// signed operand pairs against the multiplier's product table exported by ml/ax/cores.py
// (scripts/ax_unit.py writes it to TABLE: line (a & 255) * 256 + (b & 255) = p(a, b), 16-bit hex).
// pe_mul is instantiated through its AXM parameter (the path the array uses), with axk = AXK;
// AXM = 0 (EXACT) runs through the same compare, which also checks the export's ordering.
// Any X/Z bit counts as a mismatch (!==). Prints one summary line, parsed by scripts/ax_unit.py.
module tb_pe_mul_ax;
    parameter AXM   = 0;
    parameter AXK   = 0;
    parameter TABLE = "build/ax/tables/EXACT.hex";

    reg  [7:0]  a, b;
    reg  [1:0]  axk;
    wire [15:0] p;
    reg  [15:0] tbl [0:65535];
    integer i, j, bad, shown;

    pe_mul #(.AXM(AXM)) dut (.a(a), .b(b), .axk(axk), .p(p));

    initial begin
        $readmemh(TABLE, tbl);
        axk = AXK;
        bad = 0;
        shown = 0;
        for (i = 0; i < 256; i = i + 1)
            for (j = 0; j < 256; j = j + 1) begin
                a = i[7:0];
                b = j[7:0];
                #1;
                if (p !== tbl[i * 256 + j]) begin
                    bad = bad + 1;
                    if (shown < 5) begin
                        $display("  mismatch a=%0d b=%0d: rtl %h table %h", $signed(a), $signed(b), p, tbl[i * 256 + j]);
                        shown = shown + 1;
                    end
                end
            end
        $display("tb_pe_mul_ax AXM=%0d AXK=%0d: pairs=65536 mismatches=%0d", AXM, AXK, bad);
        $finish;
    end
endmodule
`default_nettype wire
