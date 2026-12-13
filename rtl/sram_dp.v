`default_nettype none
// sram_dp - simple dual-port synchronous RAM (one write port, one read port), 32-bit words.
//
// Synchronous read (registered output, updated only when re = 1), no reset and no initial
// contents, so synthesis maps it to block RAM. Used by ws_acc (stretch goal S4), which never
// reads and writes the same address in one cycle.
module sram_dp #(
    parameter DEPTH = 1024,
    parameter AW    = (DEPTH > 1) ? $clog2(DEPTH) : 1
) (
    input  wire          clk,
    input  wire          we,
    input  wire [AW-1:0] waddr,
    input  wire [31:0]   wdata,
    input  wire          re,
    input  wire [AW-1:0] raddr,
    output reg  [31:0]   rdata
);
    reg [31:0] mem [0:DEPTH-1];
    always @(posedge clk) begin
        if (we)
            mem[waddr] <= wdata;
    end
    always @(posedge clk) begin
        if (re)
            rdata <= mem[raddr];
    end
endmodule
`default_nettype wire
