`default_nettype none
// buffers - the four on-chip buffers (A, B, C, P) with a host port and engine ports.
//
// A, B and C are split into NB = N_ARR/4 single-port 32-bit banks, word-interleaved:
// word w of a buffer lives in bank (w mod NB) at offset (w div NB). This lets the engine read
// N_ARR bytes of A and of B and write N_ARR bytes of C per cycle (see docs/design_notes.md).
// P is a single bank (2 words per channel).
//
// Ownership: while eng = 1 (BUSY) the engine drives every bank and host accesses are ignored;
// otherwise the host port drives them. Host reads return data one cycle later (h_rdata).
module buffers #(
    parameter N_ARR   = 8,
    parameter A_BYTES = 16384,
    parameter B_BYTES = 16384,
    parameter C_BYTES = 16384,
    parameter P_CH    = 256,
    // derived (do not override)
    parameter NB      = N_ARR / 4,
    parameter ABW     = $clog2(A_BYTES / 4 / (N_ARR / 4)),
    parameter BBW     = $clog2(B_BYTES / 4 / (N_ARR / 4)),
    parameter CBW     = $clog2(C_BYTES / 4 / (N_ARR / 4)),
    parameter PBW     = $clog2(P_CH * 2),
    parameter EN_HWIM2COL = 0
) (
    input  wire              clk,
    input  wire              rst,
    // host port
    input  wire              h_en,
    input  wire              h_we,
    input  wire [1:0]        h_buf,     // 0 A, 1 B, 2 C, 3 P
    input  wire [13:0]       h_word,    // word index inside the buffer
    input  wire [31:0]       h_wdata,
    output reg  [31:0]       h_rdata,
    input  wire              eng,
    // engine: A and B read ports, one per bank
    input  wire [NB-1:0]     a_en,
    input  wire [NB*ABW-1:0] a_addr,
    output wire [NB*32-1:0]  a_rdata,
    input  wire [NB-1:0]     b_en,
    input  wire [NB*BBW-1:0] b_addr,
    output wire [NB*32-1:0]  b_rdata,
    // engine: C write ports (word-granular), one per bank
    input  wire [NB-1:0]     c_we,
    input  wire [NB*CBW-1:0] c_addr,
    input  wire [NB*32-1:0]  c_wdata,
    // engine: P read port
    input  wire              p_en,
    input  wire [PBW-1:0]    p_addr,
    output wire [31:0]       p_rdata,
    // S1 (EN_HWIM2COL): A broadcast write (pool unit), C read (pool unit). Tied to 0 otherwise.
    input  wire              a_bwe,
    input  wire [ABW-1:0]    a_baddr,
    input  wire [31:0]       a_bwdata,
    input  wire [NB-1:0]     c_re,
    input  wire [CBW-1:0]    c_raddr,
    output wire [NB*32-1:0]  c_rdata
);
    localparam LGNB = $clog2(NB);
    localparam integer BM = NB - 1;
    localparam [13:0]  BANK_MASK = BM[13:0];

    // Host address split: bank = word mod NB, offset = word div NB. The upper bits beyond each
    // buffer's size alias (the driver never addresses past a buffer).
    wire [13:0] h_bank = h_word & BANK_MASK;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [13:0] h_off  = h_word >> LGNB;
    /* verilator lint_on UNUSEDSIGNAL */

    wire hw_a = h_en && !eng && h_buf == 2'd0;
    wire hw_b = h_en && !eng && h_buf == 2'd1;
    wire hw_c = h_en && !eng && h_buf == 2'd2;
    wire hw_p = h_en && !eng && h_buf == 2'd3;
    wire [3:0] h_be = h_we ? 4'hF : 4'h0;

    // S1 broadcast window: A word indices with bit 13 set (byte offsets 0x8000-0xFFFF of the A
    // region) address every bank at bank-local word h_word[12:0]; reads return bank 0. Only the
    // raw HWC feature maps of the im2col mode live there. Constant 0 when EN_HWIM2COL = 0.
    wire bc = (EN_HWIM2COL != 0) && (h_buf == 2'd0) && h_word[13];

    genvar b;
    generate
        for (b = 0; b < NB; b = b + 1) begin : g_bank
            localparam [13:0] BI = b;
            wire hsel = (h_bank == BI);

            sram_sp #(.DEPTH(A_BYTES / 4 / NB)) u_a (
                .clk   (clk),
                .en    (eng ? (a_en[b] || a_bwe) : (hw_a && (hsel || bc))),
                .we    (eng ? {4{a_bwe}} : h_be),
                .addr  (eng ? (a_bwe ? a_baddr : a_addr[b*ABW +: ABW])
                            : (bc ? h_word[ABW-1:0] : h_off[ABW-1:0])),
                .wdata (eng ? a_bwdata : h_wdata),
                .rdata (a_rdata[b*32 +: 32])
            );
            sram_sp #(.DEPTH(B_BYTES / 4 / NB)) u_b (
                .clk   (clk),
                .en    (eng ? b_en[b] : (hw_b && hsel)),
                .we    (eng ? 4'h0 : h_be),
                .addr  (eng ? b_addr[b*BBW +: BBW] : h_off[BBW-1:0]),
                .wdata (h_wdata),
                .rdata (b_rdata[b*32 +: 32])
            );
            sram_sp #(.DEPTH(C_BYTES / 4 / NB)) u_c (
                .clk   (clk),
                .en    (eng ? (c_we[b] || c_re[b]) : (hw_c && hsel)),
                .we    (eng ? {4{c_we[b]}} : h_be),
                .addr  (eng ? (c_re[b] ? c_raddr : c_addr[b*CBW +: CBW]) : h_off[CBW-1:0]),
                .wdata (eng ? c_wdata[b*32 +: 32] : h_wdata),
                .rdata (c_rdata[b*32 +: 32])
            );
        end
    endgenerate

    sram_sp #(.DEPTH(P_CH * 2)) u_p (
        .clk   (clk),
        .en    (eng ? p_en : hw_p),
        .we    (eng ? 4'h0 : h_be),
        .addr  (eng ? p_addr : h_word[PBW-1:0]),
        .wdata (h_wdata),
        .rdata (p_rdata)
    );

    // Host read-back: remember which buffer and bank were read, select one cycle later.
    reg [1:0]  rd_buf;
    reg [13:0] rd_bank;
    always @(posedge clk) begin
        if (rst) begin
            rd_buf  <= 2'd0;
            rd_bank <= 14'd0;
        end else if (h_en && !h_we) begin
            rd_buf  <= h_buf;
            rd_bank <= bc ? 14'd0 : h_bank;
        end
    end

    integer i;
    always @(*) begin
        h_rdata = p_rdata;
        for (i = 0; i < NB; i = i + 1) begin
            if (rd_bank == i[13:0]) begin
                case (rd_buf)
                    2'd0:    h_rdata = a_rdata[i*32 +: 32];
                    2'd1:    h_rdata = b_rdata[i*32 +: 32];
                    2'd2:    h_rdata = c_rdata[i*32 +: 32];
                    default: h_rdata = p_rdata;
                endcase
            end
        end
    end
endmodule
`default_nettype wire
