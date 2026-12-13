`timescale 1ns/1ps
`default_nettype none
`include "build/unit/sizes.vh"
// tb_sram - random read/write/byte-enable operations on a 64-word sram_sp; rdata is dumped after
// every clock edge for scripts/check_unit.py (which models read-first, byte-enable writes).
module tb_sram;
    reg         clk = 1'b0;
    reg         en = 1'b0;
    reg  [3:0]  we = 4'd0;
    reg  [5:0]  addr = 6'd0;
    reg  [31:0] wdata = 32'd0;
    wire [31:0] rdata;
    reg  [63:0] ops [0:`SRAM_OPS-1];
    integer t, fd;

    sram_sp #(.DEPTH(64)) dut (.clk(clk), .en(en), .we(we), .addr(addr), .wdata(wdata), .rdata(rdata));

    always #5 clk = ~clk;

    initial begin
        $readmemh("build/unit/sram_ops.hex", ops);
        fd = $fopen("build/unit/sram.out", "w");
        for (t = 0; t < `SRAM_OPS; t = t + 1) begin
            @(negedge clk);
            en    = ops[t][44];
            we    = ops[t][43:40];
            addr  = ops[t][37:32];
            wdata = ops[t][31:0];
            @(posedge clk);
            #1 $fdisplay(fd, "%h", rdata);
        end
        $fclose(fd);
        $display("tb_sram: %0d operations dumped", `SRAM_OPS);
        $finish;
    end
endmodule
`default_nettype wire
