`default_nettype none
// ws_array - N_ARR x N_ARR weight-stationary array of ws_pe (stretch goal S4, DATAFLOW = 1).
//
// Weights: during WLOAD, b_top (one B row per wload cycle, from feed_b) shifts down the columns.
// The first row loaded (B[k0][.]) ends in PE row N_ARR-1, the last (B[k0+N_ARR-1][.]) in row 0:
// PE row i holds B[k0 + N_ARR-1-i][n0 + j].
//
// A: a_vec holds A[m][k0 .. k0+N_ARR-1] of one output row m (byte c = A[m][k0+c]). PE row i
// multiplies by B[k0+N_ARR-1-i], so it takes byte N_ARR-1-i, delayed by i cycles (the row skew):
// row m reaches PE (i, j) i + j cycles after a_vec. Each PE adds two cycles to the partial sum,
// so the sum for (m, j) leaves the bottom of column j N_ARR + 1 + j cycles after a_vec.
module ws_array #(
    parameter N_ARR = 8
) (
    input  wire                 clk,
    input  wire                 rst,
    input  wire                 clr,
    input  wire                 wload,
    input  wire [N_ARR*8-1:0]   b_top,
    input  wire [N_ARR*8-1:0]   a_vec,
    output wire [N_ARR*32-1:0]  psum_bot
);
    localparam W = N_ARR + 1;   // nets per row include one past the last PE

    /* verilator lint_off UNUSEDSIGNAL */
    wire [N_ARR*W*8-1:0]           a_h;   // the a_out of the last column is not used
    wire [(N_ARR+1)*N_ARR*8-1:0]   w_v;   // the w of the last row feeds nothing
    /* verilator lint_on UNUSEDSIGNAL */
    wire [(N_ARR+1)*N_ARR*32-1:0]  ps_v;

    assign w_v[0 +: N_ARR*8]   = b_top;
    assign ps_v[0 +: N_ARR*32] = {N_ARR*32{1'b0}};

    genvar i, j, s;
    generate
        for (i = 0; i < N_ARR; i = i + 1) begin : g_skew
            if (i == 0) begin : g_none
                assign a_h[0 +: 8] = a_vec[(N_ARR-1)*8 +: 8];
            end else begin : g_chain
                reg [7:0] sk [0:i-1];
                always @(posedge clk) begin
                    if (rst || clr)
                        sk[0] <= 8'd0;
                    else
                        sk[0] <= a_vec[(N_ARR-1-i)*8 +: 8];
                end
                for (s = 1; s < i; s = s + 1) begin : g_stage
                    always @(posedge clk) begin
                        if (rst || clr)
                            sk[s] <= 8'd0;
                        else
                            sk[s] <= sk[s-1];
                    end
                end
                assign a_h[(i*W)*8 +: 8] = sk[i-1];
            end
        end

        for (i = 0; i < N_ARR; i = i + 1) begin : g_row
            for (j = 0; j < N_ARR; j = j + 1) begin : g_col
                ws_pe u_pe (
                    .clk      (clk),
                    .rst      (rst),
                    .clr      (clr),
                    .wload    (wload),
                    .w_in     (w_v[(i*N_ARR + j)*8 +: 8]),
                    .w        (w_v[((i+1)*N_ARR + j)*8 +: 8]),
                    .a_in     (a_h[(i*W + j)*8 +: 8]),
                    .a_out    (a_h[(i*W + j + 1)*8 +: 8]),
                    .psum_in  (ps_v[(i*N_ARR + j)*32 +: 32]),
                    .psum_out (ps_v[((i+1)*N_ARR + j)*32 +: 32])
                );
            end
        end
    endgenerate

    assign psum_bot = ps_v[N_ARR*N_ARR*32 +: N_ARR*32];
endmodule
`default_nettype wire
