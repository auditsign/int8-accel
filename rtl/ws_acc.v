`default_nettype none
// ws_acc - per-column INT32 accumulator memories for the weight-stationary dataflow (S4).
//
// Column j has a ROWS-deep simple dual-port RAM holding the running sums C[m0+m][n0+j] of the
// current chunk of output rows. A row fetched by the A feeder in cycle tau (a_issue) leaves the
// bottom of column j in cycle tau + N_ARR + 3 + j (feeder 2, ws_array N_ARR + 1 + j). The RAM read
// for its read-modify-write is issued one cycle earlier, so the old sum is on rdata exactly when
// the partial sum arrives; the first k tile of a chunk (first = 1) writes the partial sum alone.
// Rows arrive one per cycle in order, so each column just counts reads and writes.
//
// drain_re / drain_row read one whole row (all columns, same address) for the PPU; acc_out is
// the RAM read data, valid the cycle after the read.
module ws_acc #(
    parameter N_ARR = 8,
    parameter ROWS  = 1024,
    parameter RW    = (ROWS > 1) ? $clog2(ROWS) : 1
) (
    input  wire                 clk,
    input  wire                 rst,
    input  wire                 clr,         // k-tile start: row counters and delay line to 0
    input  wire                 first,       // first k tile of the chunk
    input  wire                 a_issue,
    input  wire [N_ARR*32-1:0]  psum_bot,
    input  wire                 drain_re,
    input  wire [RW-1:0]        drain_row,
    output wire [N_ARR*32-1:0]  acc_out
);
    localparam D0 = N_ARR + 2;           // a_issue -> column 0 RAM read
    localparam DL = D0 + N_ARR;          // delay line length

    // vd[x] = a_issue delayed by x + 1 cycles
    reg [DL-1:0] vd;
    always @(posedge clk) begin
        if (rst || clr)
            vd <= {DL{1'b0}};
        else
            vd <= {vd[DL-2:0], a_issue};
    end

    genvar j;
    generate
        for (j = 0; j < N_ARR; j = j + 1) begin : g_col
            wire          rd_v = vd[D0+j-1];          // read for the RMW (delay D0 + j)
            wire          wr_v = vd[D0+j];            // write one cycle later
            reg  [RW-1:0] rcnt, wcnt;
            wire [31:0]   rdata;
            wire [31:0]   psum = psum_bot[j*32 +: 32];
            always @(posedge clk) begin
                if (rst || clr) begin
                    rcnt <= {RW{1'b0}};
                    wcnt <= {RW{1'b0}};
                end else begin
                    if (rd_v)
                        rcnt <= rcnt + {{(RW-1){1'b0}}, 1'b1};
                    if (wr_v)
                        wcnt <= wcnt + {{(RW-1){1'b0}}, 1'b1};
                end
            end
            sram_dp #(.DEPTH(ROWS)) u_mem (
                .clk   (clk),
                .we    (wr_v),
                .waddr (wcnt),
                .wdata (first ? psum : rdata + psum),
                .re    (drain_re || rd_v),
                .raddr (drain_re ? drain_row : rcnt),
                .rdata (rdata)
            );
            assign acc_out[j*32 +: 32] = rdata;
        end
    endgenerate
endmodule
`default_nettype wire
