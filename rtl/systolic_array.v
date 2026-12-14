`default_nettype none
// systolic_array - N_ARR x N_ARR output-stationary PE grid.
//
// Dataflow (see docs/design_notes.md):
//   - a_left[i] is the A byte for array row i. It arrives already skewed (row i is i cycles
//     late) because the A feeder staggers its word fetches by row; A then moves right one PE
//     per cycle through each PE's a_out register.
//   - b_top[j] is the B byte for array column j, unskewed (all columns carry the same k in a
//     cycle). The edge skew registers below delay column j by j cycles, so B[k][j] meets
//     A[i][k] in PE(i,j) at the same cycle (stream cycle 2 + k + i + j). B moves down one PE per
//     cycle through b_out.
//   - shift: every accumulator loads the one below (the bottom row loads 0), so the results
//     leave one row per cycle at the top; acc_top[j] is PE(0,j)'s accumulator.
//   - clr zeroes every PE register and the skew registers (tile isolation).
module systolic_array #(
    parameter N_ARR   = 8,
    parameter EN_DBUF = 0,
    parameter MP_IMPL = 0,      // Project 1 multiplier (0 NONE = Project B, 1 MUX, 2 BRICK)
    parameter AXM     = 0,      // Project 3 multiplier (0 EXACT = Project B, accel_defines.vh)
    parameter AX_LOA  = 0       // Project 3 S2: accumulator low bits with a lower-part-OR adder (0 = exact)
) (
    input  wire                 clk,
    input  wire                 rst,
    input  wire                 clr,
    input  wire                 shift,
    input  wire [N_ARR*8-1:0]   a_left,
    input  wire [N_ARR*8-1:0]   b_top,
    output wire [N_ARR*32-1:0]  acc_top,
    // S2 (EN_DBUF): capture every accumulator into its shadow / shift the shadows up one row.
    // acc_top is then the shadow chain's top row, so the PPU reads the previous tile's results
    // while the accumulators compute the next tile.
    input  wire                 cap,
    input  wire                 dshift,
    // Project 1: lane mode, a register in the controller broadcast to every PE (constant for a GEMM)
    input  wire [1:0]           prec,
    // Project 3: DRUM_RC's k setting, latched at START in the controller and broadcast likewise
    input  wire [1:0]           axk
);
    localparam W = N_ARR + 1;   // nets per row/column include one past the last PE

    // a_h[(i*W + j)*8]: A byte entering PE(i,j) from the left (j = N_ARR leaves the array)
    // b_v[(i*N_ARR + j)*8]: B byte entering PE(i,j) from above (row i = N_ARR leaves the array)
    // acc_v[(i*N_ARR + j)*32]: accumulator of PE(i,j); row N_ARR is the constant 0 below the grid
    /* verilator lint_off UNUSEDSIGNAL */
    wire [N_ARR*W*8-1:0]           a_h;   // the a_out of the last column is not used
    wire [W*N_ARR*8-1:0]           b_v;   // the b_out of the last row is not used
    /* verilator lint_on UNUSEDSIGNAL */
    wire [(N_ARR+1)*N_ARR*32-1:0]  acc_v;

    assign acc_v[N_ARR*N_ARR*32 +: N_ARR*32] = {N_ARR*32{1'b0}};
    /* verilator lint_off UNUSEDSIGNAL */
    wire [(N_ARR+1)*N_ARR*32-1:0]  sh_v;  // shadow chain (S2), all zero when EN_DBUF = 0
    /* verilator lint_on UNUSEDSIGNAL */
    assign sh_v[N_ARR*N_ARR*32 +: N_ARR*32] = {N_ARR*32{1'b0}};

    genvar i, j, s;
    generate
        // ------------------------------------------------------------ edge skew for B
        for (j = 0; j < N_ARR; j = j + 1) begin : g_skew
            if (j == 0) begin : g_none
                assign b_v[j*8 +: 8] = b_top[j*8 +: 8];
            end else begin : g_chain
                reg [7:0] sk [0:j-1];
                always @(posedge clk) begin
                    if (rst || clr)
                        sk[0] <= 8'd0;
                    else
                        sk[0] <= b_top[j*8 +: 8];
                end
                for (s = 1; s < j; s = s + 1) begin : g_stage
                    always @(posedge clk) begin
                        if (rst || clr)
                            sk[s] <= 8'd0;
                        else
                            sk[s] <= sk[s-1];
                    end
                end
                assign b_v[j*8 +: 8] = sk[j-1];
            end
        end

        // ------------------------------------------------------------ PE grid
        for (i = 0; i < N_ARR; i = i + 1) begin : g_row
            assign a_h[(i*W)*8 +: 8] = a_left[i*8 +: 8];
            for (j = 0; j < N_ARR; j = j + 1) begin : g_col
                pe #(.EN_DBUF(EN_DBUF), .MP_IMPL(MP_IMPL), .AXM(AXM), .AX_LOA(AX_LOA)) u_pe (
                    .clk    (clk),
                    .rst    (rst),
                    .clr    (clr),
                    .shift  (shift),
                    .a_in   (a_h[(i*W + j)*8 +: 8]),
                    .b_in   (b_v[(i*N_ARR + j)*8 +: 8]),
                    .acc_in (acc_v[((i+1)*N_ARR + j)*32 +: 32]),
                    .a_out  (a_h[(i*W + j + 1)*8 +: 8]),
                    .b_out  (b_v[((i+1)*N_ARR + j)*8 +: 8]),
                    .acc    (acc_v[(i*N_ARR + j)*32 +: 32]),
                    .cap    (cap),
                    .dshift (dshift),
                    .sh_in  (sh_v[((i+1)*N_ARR + j)*32 +: 32]),
                    .sh_out (sh_v[(i*N_ARR + j)*32 +: 32]),
                    .prec   (prec),
                    .axk    (axk)
                );
            end
        end
    endgenerate

    assign acc_top = (EN_DBUF != 0) ? sh_v[0 +: N_ARR*32] : acc_v[0 +: N_ARR*32];
endmodule
`default_nettype wire
