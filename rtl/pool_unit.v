`default_nettype none
// pool_unit - stretch goal S1 (EN_HWIM2COL = 1 only): 2x2 / stride-2 max pooling of a GEMM's INT8
// C output, written straight into the A buffer as the next layer's raw HWC feature map.
//
// C holds one row per output pixel r = y*OW + x with cw words per row (4 channels per word).
// Pooled pixel (py, px), word j = bytewise signed max of the C words
//     (r00 + {0, 1, OW, OW+1}) * cw + j,   r00 = 2*py*OW + 2*px,
// written to every A bank at bank-local address dst + (py*PW + px)*cw + j: the layout the
// im2col feeder reads. Odd last rows/columns are dropped (floor), as int_ref.maxpool2.
//
// Timing: one C read per cycle, four per output word, issued back to back from the cycle after
// start. The RAM returns a word one cycle after its read, where it is max-combined; the fourth
// completes the output word, which is written to A in that same cycle. The pass takes
// 4*PH*PW*cw read cycles plus one cycle for the last return; done pulses with the last write.
// Address arithmetic adds host-computed strides only (no multiplier):
//     pstep = 2*cw (next pooled pixel), rstep = (2*OW - 2*(PW-1))*cw (next pooled row),
//     down = OW*cw (the pixel below).
module pool_unit #(
    parameter NB  = 2,
    parameter CBW = 11,
    parameter ABW = 11
) (
    input  wire             clk,
    input  wire             rst,
    input  wire             start,
    input  wire [15:0]      c_base,   // C word address of output pixel 0
    input  wire [15:0]      cw,       // words per C row, ceil(N/4), >= 1
    input  wire [15:0]      ph,       // pooled height, >= 1
    input  wire [15:0]      pw,       // pooled width, >= 1
    input  wire [15:0]      pstep,
    input  wire [15:0]      rstep,
    input  wire [15:0]      down,
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire [15:0]      dst,      // bank-local A word address of pooled pixel 0 (ABW bits used)
    /* verilator lint_on UNUSEDSIGNAL */
    output reg              busy,
    output wire             done,
    output wire [NB-1:0]    c_re,     // C read: one bank per cycle
    output wire [CBW-1:0]   c_raddr,  // bank-local address for the enabled bank
    input  wire [NB*32-1:0] c_rdata,
    output wire             a_we,     // A broadcast write
    output wire [ABW-1:0]   a_waddr,
    output wire [31:0]      a_wdata
);
    localparam LG = (NB > 1) ? $clog2(NB) : 1;
    localparam integer BMI = NB - 1;
    localparam [15:0] BMASK = BMI[15:0];

    // ---------------------------------------------------------------- read issue
    reg        issuing;
    reg [15:0] py, px, j, r00;
    reg [1:0]  s;
    wire       last_j   = (j == cw - 16'd1);
    wire       last_px  = (px == pw - 16'd1);
    wire       last_py  = (py == ph - 16'd1);
    wire       last_all = (s == 2'd3) && last_j && last_px && last_py;
    wire [15:0] addr = r00 + j + (s[1] ? down : 16'd0) + (s[0] ? cw : 16'd0);
    /* verilator lint_off UNUSEDSIGNAL */
    wire [15:0] loc  = (NB > 1) ? (addr >> LG) : addr;   // bits above CBW never addressed
    /* verilator lint_on UNUSEDSIGNAL */
    /* verilator lint_off UNUSEDSIGNAL */
    wire [15:0] bank = addr & BMASK;     // bank index, LG bits used
    /* verilator lint_on UNUSEDSIGNAL */

    always @(posedge clk) begin
        if (rst) begin
            busy <= 1'b0; issuing <= 1'b0;
            py <= 16'd0; px <= 16'd0; j <= 16'd0; s <= 2'd0; r00 <= 16'd0;
        end else if (start) begin
            busy <= 1'b1; issuing <= 1'b1;
            py <= 16'd0; px <= 16'd0; j <= 16'd0; s <= 2'd0; r00 <= c_base;
        end else begin
            if (done)
                busy <= 1'b0;
            if (issuing) begin
                s <= s + 2'd1;
                if (s == 2'd3) begin
                    if (!last_j)
                        j <= j + 16'd1;
                    else begin
                        j <= 16'd0;
                        if (!last_px) begin
                            px  <= px + 16'd1;
                            r00 <= r00 + pstep;
                        end else begin
                            px  <= 16'd0;
                            r00 <= r00 + rstep;
                            if (last_py)
                                issuing <= 1'b0;
                            else
                                py <= py + 16'd1;
                        end
                    end
                end
            end
        end
    end

    genvar gb;
    generate
        for (gb = 0; gb < NB; gb = gb + 1) begin : g_re
            localparam [15:0] B16 = gb;
            assign c_re[gb] = issuing && (bank == B16);
        end
    endgenerate
    assign c_raddr = loc[CBW-1:0];

    // ---------------------------------------------------------------- data return and max
    reg        v_d, last_d;
    reg [1:0]  s_d;
    reg [LG-1:0] bank_d;
    reg [ABW-1:0] dptr;
    reg [31:0] mx;
    always @(posedge clk) begin
        if (rst || start) begin
            v_d <= 1'b0; last_d <= 1'b0; s_d <= 2'd0; bank_d <= {LG{1'b0}};
        end else begin
            v_d    <= issuing;
            last_d <= issuing && last_all;
            s_d    <= s;
            bank_d <= bank[LG-1:0];
        end
    end

    wire [31:0] rd = c_rdata[bank_d*32 +: 32];

    function [31:0] bmax;           // bytewise signed max
        input [31:0] x, y;
        integer b;
        begin
            for (b = 0; b < 4; b = b + 1)
                bmax[b*8 +: 8] = ($signed(x[b*8 +: 8]) > $signed(y[b*8 +: 8])) ? x[b*8 +: 8] : y[b*8 +: 8];
        end
    endfunction

    wire [31:0] mx_next = (s_d == 2'd0) ? rd : bmax(mx, rd);
    always @(posedge clk) begin
        if (rst || start) begin
            mx   <= 32'd0;
            dptr <= dst[ABW-1:0];
        end else if (v_d) begin
            mx <= mx_next;
            if (s_d == 2'd3)
                dptr <= dptr + {{(ABW-1){1'b0}}, 1'b1};
        end
    end

    assign a_we    = v_d && (s_d == 2'd3);
    assign a_waddr = dptr;
    assign a_wdata = mx_next;
    assign done    = v_d && last_d;
endmodule
`default_nettype wire
