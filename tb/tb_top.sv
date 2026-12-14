`timescale 1ns/1ps
`default_nettype none
// tb_top - Icarus command-script testbench for accel_top, the cross-check of the Verilator
// harness (tb/verilator/sim_main.cpp). Same commands, same dump and PERF formats, same final
// RESULT line. Plusargs: +cmd=<script> +max_cycles=<n> [+vcd=<file>].
module tb_top #(
    parameter N_ARR       = 8,
    parameter PPU_STAGES  = 3,
    parameter EN_HWIM2COL = 0,    // stretch goal S1 (default off = Project B)
    parameter EN_DBUF     = 0,    // stretch goal S2 (default off)
    parameter DATAFLOW    = 0,    // stretch goal S4 (0 = output-stationary)
    parameter MP_IMPL     = 0,    // Project 1 PE multiplier (0 NONE = Project B, 1 MUX, 2 BRICK)
    parameter AXM         = 0,    // Project 3 approximate multiplier (0 EXACT = Project B, 1..8)
    parameter AX_LOA      = 0     // Project 3 S2 LOA accumulator low bits (0 = exact adder)
) ();
    reg         clk = 1'b0;
    reg         rst = 1'b1;
    reg  [17:0] bus_addr = 18'd0;
    reg  [31:0] bus_wdata = 32'd0;
    reg         bus_we = 1'b0;
    reg         bus_re = 1'b0;
    wire [31:0] bus_rdata;
    wire        bus_rvalid;
    wire        irq_done;

    accel_top #(.N_ARR(N_ARR), .PPU_STAGES(PPU_STAGES), .EN_HWIM2COL(EN_HWIM2COL),
                .EN_DBUF(EN_DBUF), .DATAFLOW(DATAFLOW), .MP_IMPL(MP_IMPL), .AXM(AXM), .AX_LOA(AX_LOA)) dut (
        .clk(clk), .rst(rst), .bus_addr(bus_addr), .bus_wdata(bus_wdata), .bus_we(bus_we),
        .bus_re(bus_re), .bus_rdata(bus_rdata), .bus_rvalid(bus_rvalid), .irq_done(irq_done)
    );

    always #5 clk = ~clk;

    reg [8*1024-1:0] cmdfile, vcdfile, line, fname, estr;
    reg [8*16-1:0]   cmd;
    reg [31:0]       addr, data, expv, rv, pc, pm, ps;
    integer          fd, ofd, n, i, lineno, limit, wstart, nf;
    reg [63:0]       cyc, max_cyc;

    // one cycle; inputs set before the call are sampled at the rising edge
    task tick;
        begin
            @(posedge clk);
            #1;
            cyc = cyc + 1;
            if (cyc > max_cyc) begin
                $display("SIM cycles=%0d", cyc);
                $display("RESULT TIMEOUT cycles=%0d", cyc);
                $finish;
            end
        end
    endtask

    task bus_write(input [31:0] a, input [31:0] d);
        begin
            bus_addr = a[17:0]; bus_wdata = d; bus_we = 1'b1; bus_re = 1'b0;
            tick;
            bus_we = 1'b0;
        end
    endtask

    task bus_read(input [31:0] a, output [31:0] d);
        begin
            bus_addr = a[17:0]; bus_we = 1'b0; bus_re = 1'b1;
            tick;
            bus_re = 1'b0;
            if (!bus_rvalid) fail("bus_rvalid not asserted");
            d = bus_rdata;
        end
    endtask

    task fail(input [8*128-1:0] why);
        begin
            $display("SIM cycles=%0d", cyc);
            $display("RESULT FAIL %0s", why);
            $finish;
        end
    endtask

    initial begin
        cyc = 0;
        if (!$value$plusargs("cmd=%s", cmdfile)) begin
            $display("RESULT FAIL no +cmd=");
            $finish;
        end
        if (!$value$plusargs("max_cycles=%d", max_cyc)) max_cyc = 64'd100000000;
        if ($value$plusargs("vcd=%s", vcdfile)) begin
            $dumpfile(vcdfile);
            $dumpvars(0, tb_top);
        end
        fd = $fopen(cmdfile, "r");
        if (fd == 0) fail("cannot open command script");
        repeat (4) tick;
        rst = 1'b0;
        tick;
        lineno = 0;
        while (!$feof(fd)) begin
            line = 0;
            if ($fgets(line, fd) == 0) line = 0;
            lineno = lineno + 1;
            cmd = 0;
            nf = $sscanf(line, "%s", cmd);
            if (nf != 1 || cmd[7:0] == "#") begin
                // blank line or comment
            end else if (cmd == "W") begin
                nf = $sscanf(line, "%s %h %h", cmd, addr, data);
                bus_write(addr, data);
            end else if (cmd == "R") begin
                estr = 0;
                nf = $sscanf(line, "%s %h %s", cmd, addr, estr);
                bus_read(addr, rv);
                if (estr[7:0] != "*") begin
                    nf = $sscanf(estr, "%h", expv);
                    if (rv !== expv) begin
                        $display("SIM cycles=%0d", cyc);
                        $display("RESULT FAIL line %0d: R %05h got %08h expected %08h", lineno, addr, rv, expv);
                        $finish;
                    end
                end
            end else if (cmd == "WAIT_DONE") begin
                nf = $sscanf(line, "%s %d", cmd, limit);
                wstart = cyc;
                bus_read(32'h04, rv);
                while (rv[1] !== 1'b1) begin
                    if (cyc - wstart > limit) begin
                        $display("SIM cycles=%0d", cyc);
                        $display("RESULT FAIL line %0d: WAIT_DONE timeout after %0d cycles", lineno, cyc - wstart);
                        $finish;
                    end
                    bus_read(32'h04, rv);
                end
            end else if (cmd == "DUMP") begin
                fname = 0;
                nf = $sscanf(line, "%s %h %d %s", cmd, addr, n, fname);
                ofd = $fopen(fname, "w");
                if (ofd == 0) fail("cannot open dump file");
                for (i = 0; i < n; i = i + 1) begin
                    bus_read(addr + 4 * i, rv);
                    $fdisplay(ofd, "%08h", rv);
                end
                $fclose(ofd);
            end else if (cmd == "PERF") begin
                fname = 0;
                nf = $sscanf(line, "%s %s", cmd, fname);
                bus_read(32'h28, pc);
                bus_read(32'h2C, pm);
                bus_read(32'h30, ps);
                ofd = $fopen(fname, "w");
                if (ofd == 0) fail("cannot open perf file");
                $fdisplay(ofd, "{\"cycles\": %0d, \"mac_active\": %0d, \"stalls\": %0d}", pc, pm, ps);
                $fclose(ofd);
            end else if (cmd == "END") begin
                $display("SIM cycles=%0d", cyc);
                $display("RESULT PASS");
                $finish;
            end else begin
                $display("SIM cycles=%0d", cyc);
                $display("RESULT FAIL line %0d: unknown command", lineno);
                $finish;
            end
        end
        fail("script ended without END");
    end
endmodule
`default_nettype wire
