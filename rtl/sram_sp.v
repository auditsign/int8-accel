`default_nettype none
// sram_sp - single-port synchronous RAM, 32-bit words, per-byte write enables.
//
// Synchronous read (registered output, read-first on a simultaneous write), no reset on the
// array or the read register, and no initial contents, so synthesis maps it to block RAM.
// rdata changes only in cycles with en = 1.
module sram_sp #(
    parameter DEPTH = 1024,
    parameter AW    = (DEPTH > 1) ? $clog2(DEPTH) : 1
) (
    input  wire          clk,
    input  wire          en,
    input  wire [3:0]    we,      // byte enables, bit i writes wdata[8i+7:8i]
    input  wire [AW-1:0] addr,
    input  wire [31:0]   wdata,
    output reg  [31:0]   rdata
);
    reg [31:0] mem [0:DEPTH-1];

    always @(posedge clk) begin
        if (en) begin
            if (we[0]) mem[addr][7:0]   <= wdata[7:0];
            if (we[1]) mem[addr][15:8]  <= wdata[15:8];
            if (we[2]) mem[addr][23:16] <= wdata[23:16];
            if (we[3]) mem[addr][31:24] <= wdata[31:24];
            rdata <= mem[addr];
        end
    end
endmodule
`default_nettype wire
