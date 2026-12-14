`default_nettype none
// Synthesis wrapper: accel_top with every bus input and output registered, so all timing paths
// measured by nextpnr are register to register (no unconstrained pad-to-register paths). The
// reset is registered too (synchronous, active high, as everywhere in the design). The extra
// pipeline stage on the bus only shifts host transactions by a cycle; it is not part of the
// cycle counts reported for the accelerator (those come from accel_top's PERF counters).
module accel_wrap #(
    parameter N_ARR      = 8,
    parameter PPU_STAGES = 3,
    parameter A_BYTES    = 16384,
    parameter B_BYTES    = 16384,
    parameter C_BYTES    = 16384,
    parameter P_CH       = 256,
    parameter DATAFLOW   = 0,        // stretch goal S4: 1 = weight-stationary engine
    parameter MP_IMPL    = 0,        // Project 1 PE multiplier: 0 NONE, 1 MUX, 2 BRICK
    parameter AXM        = 0,        // Project 3 PE multiplier: 0 EXACT, 1..8 (rtl/accel_defines.vh)
    parameter AX_LOA     = 0         // Project 3 S2: LOA accumulator low bits (0 = exact adder)
) (
    input  wire        clk,
    input  wire        rst,
    input  wire [17:0] bus_addr,
    input  wire [31:0] bus_wdata,
    input  wire        bus_we,
    input  wire        bus_re,
    output reg  [31:0] bus_rdata,
    output reg         bus_rvalid,
    output reg         irq_done
);
    reg        rst_q;
    reg [17:0] addr_q;
    reg [31:0] wdata_q;
    reg        we_q, re_q;

    wire [31:0] rdata_w;
    wire        rvalid_w, irq_w;

    always @(posedge clk) begin
        rst_q   <= rst;
        addr_q  <= bus_addr;
        wdata_q <= bus_wdata;
        if (rst_q) begin
            we_q       <= 1'b0;
            re_q       <= 1'b0;
            bus_rvalid <= 1'b0;
            irq_done   <= 1'b0;
        end else begin
            we_q       <= bus_we;
            re_q       <= bus_re;
            bus_rvalid <= rvalid_w;
            irq_done   <= irq_w;
        end
        bus_rdata <= rdata_w;
    end

    accel_top #(
        .N_ARR(N_ARR), .PPU_STAGES(PPU_STAGES), .A_BYTES(A_BYTES), .B_BYTES(B_BYTES),
        .C_BYTES(C_BYTES), .P_CH(P_CH), .DATAFLOW(DATAFLOW),
        .MP_IMPL(MP_IMPL), .AXM(AXM), .AX_LOA(AX_LOA)
    ) u_top (
        .clk(clk), .rst(rst_q),
        .bus_addr(addr_q), .bus_wdata(wdata_q), .bus_we(we_q), .bus_re(re_q),
        .bus_rdata(rdata_w), .bus_rvalid(rvalid_w), .irq_done(irq_w)
    );
endmodule

`default_nettype wire
