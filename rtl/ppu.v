`default_nettype none
// ppu - post-processing unit: N_ARR lanes, one array row per cycle.
//
// Per lane n (PROJECT_B_PLAN.md section 2.2, identical to ml/int_ref.py requant/raw_out):
//   s = acc + b_q                                   (33-bit, both operands sign-extended)
//   INT8 mode : y = clamp(((s * m) + 2^(sh-1)) >>> sh, lo, hi), no rounding term when sh = 0
//               lo = 0 with RELU, else -128; hi = 127
//   RAW mode  : y = s[31:0]   (acc + b_q; the legal domain fits INT32)
//
// Widths: |s| < 2^32 and m < 2^16, so |s*m| < 2^48 and |s*m + 2^46| < 2^49: a 51-bit signed
// intermediate is exact. m is zero-extended to a signed 17-bit operand so the product stays
// signed; the rounding constant is built from a sized 51-bit one so it is right for sh >= 33.
//
// Pipeline (PPU_STAGES = 2 or 3; in_valid -> out_valid latency = PPU_STAGES cycles):
//   stage 1: bias add                      (registered)
//   stage 2: multiply by m, add rounding   (registered only when PPU_STAGES = 3)
//   stage 3: arithmetic shift, clamp/raw   (registered output)
// Each stage register loads only when its valid bit is set, so the output holds its value
// until the next valid row (the C writer relies on this for the 4 RAW-mode write beats).
//
// Per-lane parameters are written by the controller during LOAD_PARAMS:
//   prm_sel = 0 -> b_q = prm_data;  prm_sel = 1 -> m = prm_data[15:0], sh = prm_data[21:16]
module ppu #(
    parameter N_ARR      = 8,
    parameter PPU_STAGES = 3,
    parameter LANE_W     = (N_ARR > 1) ? $clog2(N_ARR) : 1
) (
    input  wire                 clk,
    input  wire                 rst,
    input  wire                 prm_we,
    input  wire [LANE_W-1:0]    prm_lane,
    input  wire                 prm_sel,
    input  wire [31:0]          prm_data,
    input  wire                 in_valid,
    input  wire                 in_relu,
    input  wire                 in_raw,
    input  wire [N_ARR*32-1:0]  in_acc,
    output wire                 out_valid,
    output wire [N_ARR*32-1:0]  out_y
);
    // ---------------------------------------------------------------- valid / mode pipeline
    reg        v1, v2, v3;
    reg        relu1, relu2, raw1, raw2;
    wire       v2_in    = (PPU_STAGES == 3) ? v2    : v1;
    wire       relu2_in = (PPU_STAGES == 3) ? relu2 : relu1;
    wire       raw2_in  = (PPU_STAGES == 3) ? raw2  : raw1;

    always @(posedge clk) begin
        if (rst) begin
            v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0;
            relu1 <= 1'b0; relu2 <= 1'b0; raw1 <= 1'b0; raw2 <= 1'b0;
        end else begin
            v1 <= in_valid;
            v2 <= v1;
            v3 <= v2_in;
            if (in_valid) begin relu1 <= in_relu; raw1 <= in_raw; end
            if (v1)       begin relu2 <= relu1;   raw2 <= raw1;   end
        end
    end
    assign out_valid = v3;

    // ---------------------------------------------------------------- lanes
    genvar n;
    generate
        for (n = 0; n < N_ARR; n = n + 1) begin : g_lane
            localparam [LANE_W-1:0] LANE = n;
            reg  [31:0]        bq;
            reg  [15:0]        mm;
            reg  [5:0]         sh;

            always @(posedge clk) begin
                if (rst) begin
                    bq <= 32'd0; mm <= 16'd0; sh <= 6'd0;
                end else if (prm_we && prm_lane == LANE) begin
                    if (prm_sel) begin
                        mm <= prm_data[15:0];
                        sh <= prm_data[21:16];
                    end else begin
                        bq <= prm_data;
                    end
                end
            end

            // stage 1: bias add in 33 bits
            wire [31:0]        acc = in_acc[n*32 +: 32];
            reg  signed [32:0] s1;
            reg  [15:0]        m1;
            reg  [5:0]         sh1;
            always @(posedge clk) begin
                if (rst) begin
                    s1 <= 33'sd0; m1 <= 16'd0; sh1 <= 6'd0;
                end else if (in_valid) begin
                    s1  <= $signed({acc[31], acc}) + $signed({bq[31], bq});
                    m1  <= mm;
                    sh1 <= sh;
                end
            end

            // stage 2: multiply by m and add the rounding term 2^(sh-1)
            wire signed [49:0] prod = s1 * $signed({1'b0, m1});
            wire signed [50:0] rnd  = (sh1 == 6'd0) ? 51'sd0 : (51'sd1 <<< (sh1 - 6'd1));
            wire signed [50:0] v_c  = {prod[49], prod} + rnd;

            reg  signed [50:0] v2r;
            reg         [31:0] s2;     // only the RAW path needs the delayed sum (INT32)
            reg  [5:0]         sh2;
            always @(posedge clk) begin
                if (rst) begin
                    v2r <= 51'sd0; s2 <= 32'd0; sh2 <= 6'd0;
                end else if (v1) begin
                    v2r <= v_c;
                    s2  <= s1[31:0];
                    sh2 <= sh1;
                end
            end

            wire signed [50:0] v_in   = (PPU_STAGES == 3) ? v2r : v_c;
            wire        [31:0] s_in   = (PPU_STAGES == 3) ? s2  : s1[31:0];
            wire        [5:0]  sh_in  = (PPU_STAGES == 3) ? sh2 : sh1;

            // stage 3: arithmetic shift (floor), clamp; or raw INT32
            wire signed [50:0] sv = v_in >>> sh_in;
            wire signed [50:0] lo = relu2_in ? 51'sd0 : -51'sd128;
            wire        [7:0]  q8 = (sv > 51'sd127) ? 8'd127 :
                                    (sv < lo)       ? lo[7:0] : sv[7:0];
            reg  [31:0]        y;
            always @(posedge clk) begin
                if (rst)
                    y <= 32'd0;
                else if (v2_in)
                    y <= raw2_in ? s_in : {{24{q8[7]}}, q8};
            end
            assign out_y[n*32 +: 32] = y;
        end
    endgenerate
endmodule
`default_nettype wire
