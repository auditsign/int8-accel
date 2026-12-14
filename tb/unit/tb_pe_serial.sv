`timescale 1ns/1ps
`default_nettype none
// Unit test for rtl/stretch/pe_serial.v (stretch goal S2). Dumps, for each mode b = 8, 4, 2:
//   - every single product: all a in the mode's A range x all b-bit signed weights
//   - 3,000 dot products of length 1..8 with LFSR-random operands
// as text lines for scripts/check_pe_serial.py, which recomputes every result in Python:
//   "P <b> <a> <w> <acc>"            single product
//   "D <b> <len> <a0> <w0> ... <acc>" dot product
// Weight bit planes are walked MSB first (sign plane negated); dbl on the first k of every plane
// after the first, as pe_serial's schedule requires.
module tb_pe_serial;
    parameter OUTFILE = "build/unit/pe_serial.out";
    reg clk = 0, rst = 1, clr = 0, a_sgn = 0, neg = 0, dbl = 0, w_in = 0;
    reg [7:0] a_in = 0;
    wire [7:0] a_out;
    wire w_out;
    wire [31:0] acc;
    pe_serial dut (.clk(clk), .rst(rst), .clr(clr), .a_sgn(a_sgn), .neg(neg), .dbl(dbl), .a_in(a_in),
                   .w_in(w_in), .a_out(a_out), .w_out(w_out), .acc(acc));
    always #5 clk = ~clk;

    integer fd, b, i, k, n, len, t, ai, wi;
    reg [31:0] lfsr = 32'hACE1_2345;
    reg [7:0] av [0:7];
    reg [7:0] wv [0:7];

    function [31:0] next(input [31:0] s);
        next = {s[30:0], s[31] ^ s[21] ^ s[1] ^ s[0]};
    endfunction

    // one step: drive on the falling edge, sampled at the next rising edge
    task step(input [7:0] a, input w, input ng, input db);
        begin
            @(negedge clk);
            a_in = a; w_in = w; neg = ng; dbl = db; clr = 0;
        end
    endtask

    // dot product of av/wv[0..l-1] at width bb; acc is valid 2 cycles after the last step
    task dot(input integer bb, input integer l);
        integer p, q;
        begin
            @(negedge clk); clr = 1; w_in = 0; dbl = 0; neg = 0;
            for (p = bb - 1; p >= 0; p = p - 1)
                for (q = 0; q < l; q = q + 1)
                    step(av[q], wv[q][p], p == bb - 1, (p != bb - 1) && (q == 0));
            @(negedge clk); w_in = 0; dbl = 0; neg = 0;
            @(negedge clk);
            @(negedge clk);
        end
    endtask

    initial begin
        fd = $fopen(OUTFILE, "w");
        repeat (2) @(posedge clk);
        rst = 0;
        for (b = 8; b >= 2; b = b / 2) begin
            a_sgn = (b == 8);
            for (ai = 0; ai < ((b == 8) ? 256 : (1 << b)); ai = ai + 1)
                for (wi = 0; wi < (1 << b); wi = wi + 1) begin
                    av[0] = ai[7:0]; wv[0] = wi[7:0];
                    dot(b, 1);
                    $fwrite(fd, "P %0d %0d %0d %0d\n", b, ai, wi, acc);
                end
            for (t = 0; t < 3000; t = t + 1) begin
                lfsr = next(lfsr);
                len = 1 + (lfsr % 8);
                for (k = 0; k < len; k = k + 1) begin
                    lfsr = next(lfsr); av[k] = (b == 8) ? lfsr[7:0] : (lfsr[7:0] & ((1 << b) - 1));
                    lfsr = next(lfsr); wv[k] = lfsr[7:0] & ((1 << b) - 1);
                end
                dot(b, len);
                $fwrite(fd, "D %0d %0d", b, len);
                for (k = 0; k < len; k = k + 1) $fwrite(fd, " %0d %0d", av[k], wv[k]);
                $fwrite(fd, " %0d\n", acc);
            end
        end
        $fclose(fd);
        $finish;
    end
endmodule
`default_nettype wire
