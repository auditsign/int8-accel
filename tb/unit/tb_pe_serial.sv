`timescale 1ns/1ps
`default_nettype none
// Unit test for rtl/stretch/pe_serial.v (stretch goal S2). Dumps, for each mode b = 8, 4, 2, text
// lines for scripts/check_pe_serial.py, which recomputes every result in Python:
//   "P <b> <a> <w> <acc>"            every single product: all a in the mode's A range x all b-bit
//                                    signed weights (the PE's drain inputs held idle)
//   "D <b> <len> <a0> <w0> ... <acc>" 3,000 dot products of length 1..8, LFSR-random operands
// Drain checks, on a column of R PEs chained like an array column (acc_in of row r = acc of row
// r + 1, zeros into the bottom row), each row with its own random dot product, CD tiles per mode:
//   "A <b> <len> <row 0 pairs> ... <row R-1 pairs> <top x R> <col x R>"  shift drain (EN_DBUF = 0):
//       top = row 0's acc before each of the R shift cycles (must be rows 0..R-1 in order); col =
//       every row's acc after R shifts (must be 0: zeros shifted in). Shift cycles drive non-zero
//       operands, dbl and neg (shift must win), and the next tile starts from that state (clr must
//       clean it).
//   "B <b> <len> <row pairs ...> <top x (R + 1)>"  shadow drain (EN_DBUF = 1): cap copies the
//       finished tile into the shadows, which are drained with dshift while the next tile computes
//       in acc; top = row 0's shadow before each dshift and after the last (rows 0..R-1, then 0).
// Weight bit planes are walked MSB first (sign plane negated); dbl on the first k of every plane
// after the first, as pe_serial's schedule requires.
module tb_pe_serial;
    parameter OUTFILE = "build/unit/pe_serial.out";
    localparam R  = 4;          // column height for the drain checks
    localparam CD = 500;        // drain-check tiles per mode and per drain kind
    reg clk = 0, rst = 1, clr = 0, a_sgn = 0, neg = 0, dbl = 0, w_in = 0;
    reg [7:0] a_in = 0;
    wire [7:0] a_out;
    wire w_out;
    wire [31:0] acc;
    // drain inputs tied idle, explicitly (left unconnected, shift would float to z)
    pe_serial dut (.clk(clk), .rst(rst), .clr(clr), .a_sgn(a_sgn), .neg(neg), .dbl(dbl), .a_in(a_in),
                   .w_in(w_in), .a_out(a_out), .w_out(w_out), .acc(acc), .shift(1'b0), .acc_in(32'd0),
                   .cap(1'b0), .dshift(1'b0), .sh_in(32'd0), .sh_out());
    always #5 clk = ~clk;

    // ---- drain columns: column 0 drains through shift (EN_DBUF = 0), column 1 through the shadow
    reg cclr = 0, cneg = 0, cdbl = 0, cshift = 0, ccap = 0, cdshift = 0;
    reg [8*R-1:0] ca = 0;       // row r's A operand: ca[8r +: 8]
    reg [R-1:0]   cw = 0;       // row r's weight bit
    wire [32*R-1:0] acc_c0, acc_c1, sh_c1;
    genvar g;
    generate
        for (g = 0; g < R; g = g + 1) begin : g_row
            wire [31:0] below0, below1, sh_below;
            if (g == R - 1) begin : g_bottom
                assign below0 = 32'd0;
                assign below1 = 32'd0;
                assign sh_below = 32'd0;
            end else begin : g_mid
                assign below0 = acc_c0[32*(g+1) +: 32];
                assign below1 = acc_c1[32*(g+1) +: 32];
                assign sh_below = sh_c1[32*(g+1) +: 32];
            end
            /* verilator lint_off PINCONNECTEMPTY */
            pe_serial #(.EN_DBUF(0)) u_c0 (.clk(clk), .rst(rst), .clr(cclr), .a_sgn(a_sgn), .neg(cneg),
                .dbl(cdbl), .a_in(ca[8*g +: 8]), .w_in(cw[g]), .a_out(), .w_out(), .acc(acc_c0[32*g +: 32]),
                .shift(cshift), .acc_in(below0), .cap(1'b0), .dshift(1'b0), .sh_in(32'd0), .sh_out());
            pe_serial #(.EN_DBUF(1)) u_c1 (.clk(clk), .rst(rst), .clr(cclr), .a_sgn(a_sgn), .neg(cneg),
                .dbl(cdbl), .a_in(ca[8*g +: 8]), .w_in(cw[g]), .a_out(), .w_out(), .acc(acc_c1[32*g +: 32]),
                .shift(1'b0), .acc_in(below1), .cap(ccap), .dshift(cdshift), .sh_in(sh_below),
                .sh_out(sh_c1[32*g +: 32]));
            /* verilator lint_on PINCONNECTEMPTY */
        end
    endgenerate

    integer fd, b, i, k, n, len, t, ai, wi, r, p, q, dcnt, ndone, rr, kk;
    reg [31:0] lfsr = 32'hACE1_2345;
    reg [7:0] av [0:7];
    reg [7:0] wv [0:7];
    reg [7:0] cav [0:R-1][0:7];     // column tile operands, per row
    reg [7:0] cwv [0:R-1][0:7];
    reg [7:0] pav [0:R-1][0:7];     // the previous tile's (being drained from the shadows)
    reg [7:0] pwv [0:R-1][0:7];
    reg [31:0] top [0:R];
    integer plen, draining;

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

    // random operands for one column tile at width bb: every row its own vectors, length len
    task col_operands(input integer bb);
        begin
            lfsr = next(lfsr);
            len = 1 + (lfsr % 8);
            for (r = 0; r < R; r = r + 1)
                for (k = 0; k < len; k = k + 1) begin
                    lfsr = next(lfsr); cav[r][k] = (bb == 8) ? lfsr[7:0] : (lfsr[7:0] & ((1 << bb) - 1));
                    lfsr = next(lfsr); cwv[r][k] = lfsr[7:0] & ((1 << bb) - 1);
                end
        end
    endtask

    // one column cycle (falling edge): also runs the shadow drain of column 1 if one is in progress
    // (sample row 0's shadow, then dshift for R cycles; the (R + 1)th sample must be 0)
    task ccycle(input [8*R-1:0] a, input [R-1:0] w, input ng, input db, input cl);
        begin
            @(negedge clk);
            ca = a; cw = w; cneg = ng; cdbl = db; cclr = cl; ccap = 0; cdshift = 0;
            if (draining) begin
                top[dcnt] = sh_c1[31:0];
                if (dcnt < R) cdshift = 1;
                dcnt = dcnt + 1;
                if (dcnt > R) begin
                    draining = 0;
                    $fwrite(fd, "B %0d %0d", b, plen);
                    for (rr = 0; rr < R; rr = rr + 1)
                        for (kk = 0; kk < plen; kk = kk + 1) $fwrite(fd, " %0d %0d", pav[rr][kk], pwv[rr][kk]);
                    for (rr = 0; rr <= R; rr = rr + 1) $fwrite(fd, " %0d", top[rr]);
                    $fwrite(fd, "\n");
                    ndone = ndone + 1;
                end
            end
        end
    endtask

    // compute the current column tile (cav/cwv, len) in both columns: clr, the planes, 2 flush cycles
    // (padded so a shadow drain in progress finishes first); acc is final at the falling edge after
    task col_tile(input integer bb);
        reg [8*R-1:0] abus;
        reg [R-1:0] wbus;
        begin
            ccycle(0, 0, 0, 0, 1);
            for (p = bb - 1; p >= 0; p = p - 1)
                for (q = 0; q < len; q = q + 1) begin
                    for (r = 0; r < R; r = r + 1) begin
                        abus[8*r +: 8] = cav[r][q];
                        wbus[r] = cwv[r][q][p];
                    end
                    ccycle(abus, wbus, p == bb - 1, (p != bb - 1) && (q == 0), 0);
                end
            ccycle(0, 0, 0, 0, 0);
            while (draining) ccycle(0, 0, 0, 0, 0);   // zero-weight cycles leave acc unchanged
            ccycle(0, 0, 0, 0, 0);
        end
    endtask

    initial begin
        fd = $fopen(OUTFILE, "w");
        draining = 0; dcnt = 0; ndone = 0; plen = 0;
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
        // shift drain (column 0)
        for (b = 8; b >= 2; b = b / 2) begin
            a_sgn = (b == 8);
            for (t = 0; t < CD; t = t + 1) begin
                col_operands(b);
                col_tile(b);
                // row 0's acc before each shift; shift cycles drive non-zero operands, dbl and neg
                for (i = 0; i < R; i = i + 1) begin
                    lfsr = next(lfsr);
                    @(negedge clk);
                    top[i] = acc_c0[31:0];
                    ca = {R{lfsr[7:0] | 8'h01}}; cw = {R{1'b1}}; cneg = lfsr[8]; cdbl = 1; cshift = 1;
                end
                @(negedge clk); cshift = 0;   // the operands stay non-zero: the next tile's clr must clean acc
                $fwrite(fd, "A %0d %0d", b, len);
                for (r = 0; r < R; r = r + 1)
                    for (k = 0; k < len; k = k + 1) $fwrite(fd, " %0d %0d", cav[r][k], cwv[r][k]);
                for (i = 0; i < R; i = i + 1) $fwrite(fd, " %0d", top[i]);
                for (r = 0; r < R; r = r + 1) $fwrite(fd, " %0d", acc_c0[32*r +: 32]);
                $fwrite(fd, "\n");
            end
        end
        // shadow drain (column 1): cap tile t, then drain it while tile t + 1 computes
        for (b = 8; b >= 2; b = b / 2) begin
            a_sgn = (b == 8);
            for (t = 0; t <= CD; t = t + 1) begin
                if (t < CD) begin
                    col_operands(b);
                    col_tile(b);
                end else
                    while (draining) ccycle(0, 0, 0, 0, 0);
                if (t < CD) begin
                    @(negedge clk); ccap = 1; ca = 0; cw = 0; cdbl = 0; cneg = 0; cclr = 0;
                    for (r = 0; r < R; r = r + 1)
                        for (k = 0; k < len; k = k + 1) begin
                            pav[r][k] = cav[r][k]; pwv[r][k] = cwv[r][k];
                        end
                    plen = len; draining = 1; dcnt = 0;
                end
            end
        end
        $fclose(fd);
        $finish;
    end
endmodule
`default_nettype wire
