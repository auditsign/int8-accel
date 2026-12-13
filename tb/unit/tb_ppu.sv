`timescale 1ns/1ps
`default_nettype none
`include "build/unit/sizes.vh"
// tb_ppu - 4-lane PPU. For each row of 4 vectors: write every lane's b_q and {sh, m} through the
// parameter port (as the controller does in LOAD_PARAMS), then present the 4 accumulators with
// the row's mode. Every valid output row is dumped (one lane per line) for scripts/check_unit.py.
module tb_ppu #(parameter PPU_STAGES = 3, parameter OUTFILE = "build/unit/ppu.out");
    localparam L = 4;
    reg          clk = 1'b0;
    reg          rst = 1'b1;
    reg          prm_we = 1'b0, prm_sel = 1'b0;
    reg  [1:0]   prm_lane = 2'd0;
    reg  [31:0]  prm_data = 32'd0;
    reg          in_valid = 1'b0, in_relu = 1'b0, in_raw = 1'b0;
    reg  [L*32-1:0] in_acc = {L*32{1'b0}};
    wire         out_valid;
    wire [L*32-1:0] out_y;

    reg  [31:0]  acc_m [0:`PPU_GROUPS*L-1];
    reg  [31:0]  bq_m  [0:`PPU_GROUPS*L-1];
    reg  [31:0]  msh_m [0:`PPU_GROUPS*L-1];
    reg  [3:0]   mode_m[0:`PPU_GROUPS-1];
    integer g, l, d, fd, rows;   // d is the dump loop's own index (no sharing with l)

    ppu #(.N_ARR(L), .PPU_STAGES(PPU_STAGES)) dut (
        .clk(clk), .rst(rst), .prm_we(prm_we), .prm_lane(prm_lane), .prm_sel(prm_sel),
        .prm_data(prm_data), .in_valid(in_valid), .in_relu(in_relu), .in_raw(in_raw),
        .in_acc(in_acc), .out_valid(out_valid), .out_y(out_y));

    always #5 clk = ~clk;

    always @(posedge clk) begin
        if (!rst && out_valid) begin
            for (d = 0; d < L; d = d + 1)
                $fdisplay(fd, "%h", out_y[d*32 +: 32]);
            rows = rows + 1;
        end
    end

    initial begin
        rows = 0;
        $readmemh("build/unit/ppu_acc.hex", acc_m);
        $readmemh("build/unit/ppu_bq.hex", bq_m);
        $readmemh("build/unit/ppu_msh.hex", msh_m);
        $readmemh("build/unit/ppu_mode.hex", mode_m);
        fd = $fopen(OUTFILE, "w");
        repeat (2) @(posedge clk);
        @(negedge clk) rst = 1'b0;
        for (g = 0; g < `PPU_GROUPS; g = g + 1) begin
            for (l = 0; l < L; l = l + 1) begin
                @(negedge clk);
                in_valid = 1'b0;
                prm_we = 1'b1; prm_lane = l[1:0]; prm_sel = 1'b0; prm_data = bq_m[g*L + l];
                @(negedge clk);
                prm_sel = 1'b1; prm_data = msh_m[g*L + l];
            end
            @(negedge clk);
            prm_we   = 1'b0;
            in_valid = 1'b1;
            in_relu  = mode_m[g][0];
            in_raw   = mode_m[g][1];
            in_acc   = {acc_m[g*L + 3], acc_m[g*L + 2], acc_m[g*L + 1], acc_m[g*L]};
        end
        @(negedge clk) in_valid = 1'b0;
        repeat (PPU_STAGES + 3) @(posedge clk);
        $fclose(fd);
        $display("tb_ppu (PPU_STAGES=%0d): %0d rows dumped", PPU_STAGES, rows);
        $finish;
    end
endmodule
`default_nettype wire
