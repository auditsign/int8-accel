`timescale 1ns/1ps
`default_nettype none
// tb_pe_mul - exhaustive: all 65,536 signed INT8 pairs; products are dumped for scripts/check_unit.py.
module tb_pe_mul;
    reg  [7:0]  a, b;
    wire [15:0] p;
    integer i, j, fd;

    pe_mul dut (.a(a), .b(b), .axk(2'b00), .p(p));

    initial begin
        fd = $fopen("build/unit/pe_mul.out", "w");
        for (i = 0; i < 256; i = i + 1)
            for (j = 0; j < 256; j = j + 1) begin
                a = i[7:0];
                b = j[7:0];
                #1;
                $fdisplay(fd, "%h", p);
            end
        $fclose(fd);
        $display("tb_pe_mul: 65536 products dumped");
        $finish;
    end
endmodule
`default_nettype wire
