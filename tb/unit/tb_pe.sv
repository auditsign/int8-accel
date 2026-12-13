`timescale 1ns/1ps
`default_nettype none
`include "build/unit/sizes.vh"
// tb_pe - drives one PE with the per-cycle stimulus in build/unit/pe_stim.hex and dumps
// {acc, a_out, b_out} after every clock edge. scripts/check_unit.py checks the trace.
module tb_pe;
    reg         clk = 1'b0;
    reg         rst = 1'b1;
    reg         clr = 1'b0, shift = 1'b0;
    reg  [7:0]  a = 8'd0, b = 8'd0;
    reg  [31:0] acc_in = 32'd0;
    wire [7:0]  a_out, b_out;
    wire [31:0] acc;
    reg  [63:0] stim [0:`PE_CYCLES-1];
    integer t, fd;

    pe dut (.clk(clk), .rst(rst), .clr(clr), .shift(shift), .a_in(a), .b_in(b),
            .acc_in(acc_in), .a_out(a_out), .b_out(b_out), .acc(acc));

    always #5 clk = ~clk;

    initial begin
        $readmemh("build/unit/pe_stim.hex", stim);
        fd = $fopen("build/unit/pe.out", "w");
        repeat (2) @(posedge clk);
        @(negedge clk) rst = 1'b0;
        for (t = 0; t < `PE_CYCLES; t = t + 1) begin
            @(negedge clk);
            shift  = stim[t][49];
            clr    = stim[t][48];
            a      = stim[t][47:40];
            b      = stim[t][39:32];
            acc_in = stim[t][31:0];
            @(posedge clk);
            #1 $fdisplay(fd, "%h %h %h", acc, a_out, b_out);
        end
        $fclose(fd);
        $display("tb_pe: %0d cycles dumped", `PE_CYCLES);
        $finish;
    end
endmodule
`default_nettype wire
