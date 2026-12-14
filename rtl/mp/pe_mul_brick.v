`default_nettype none
// pe_mul_brick - mixed-precision lane multiplier, MP_IMPL = BRICK (MIXPREC_PLAN.md section 2.2).
//
// Same function as pe_mul_mux (P8: one signed INT8 pair; P4: two u4 x s4 pairs; P2: four u2 x s2
// pairs; prec 11: 0), built from one shared array of 16 two-bit "bricks" instead of three
// separate multiplier groups.
//
// Decomposition. Each operand byte is split into four radix-4 digits, a = sum_i a_i 4^i and
// b = sum_j b_j 4^j (digit i = bits [2i+1:2i]). Each digit is extended to 3 bits, signed or
// unsigned according to the mode, so that the digit sum reproduces the lane values:
//   A digit i: signed only in P8 and only for i = 3 (the sign digit of a two's complement byte);
//              A lanes are unsigned in P4 and P2, so their digits are zero-extended
//   B digit j: P8: signed for j = 3; P4: signed for j = 1, 3 (the top digit of each nibble);
//              P2: every digit is a whole lane, so all four are signed
// A signed digit d1 d0 is worth -2 d1 + d0 (range -2..1), an unsigned one 2 d1 + d0 (0..3).
// Brick (i, j) multiplies the extended digits: 3-bit signed x 3-bit signed, range [-6, 9].
//
// Shift-and-add trees, selected by prec:
//   P8: p = sum over all 16 bricks of brick(i, j) * 4^(i + j)                   = a * b
//   P4: lane L (nibble L = digits 2L, 2L+1) = sum over i, j in {2L, 2L+1} of brick(i, j) *
//       4^((i - 2L) + (j - 2L)); p = lane 0 + lane 1 (8 bricks used)
//   P2: lane L = brick(L, L) (the 4 diagonal bricks); p = sum of the four lanes
// The bricks outside a mode's tree compute values that tree ignores.
// Product bounds as in pe_mul_mux (16384 / 240 / 24): the 16-bit product register is enough.
module pe_mul_brick (
    input  wire [7:0]         a,
    input  wire [7:0]         b,
    input  wire [1:0]         prec,
    output reg  signed [15:0] p
);
    localparam integer MAX_P8 = 128 * 128;
    localparam integer MAX_P4 = 2 * 15 * 8;
    localparam integer MAX_P2 = 4 * 3 * 2;
    generate
        if (MAX_P8 > 32767 || MAX_P4 > 32767 || MAX_P2 > 32767) begin : g_bad_width
            product_exceeds_16_bit_register u_stop ();
        end
    endgenerate

    wire p8m = (prec == 2'b00);
    wire p4m = (prec == 2'b01);
    wire p2m = (prec == 2'b10);

    // extended digits, 3 bits each: ax[3i+2 : 3i], bx[3j+2 : 3j]
    wire [11:0] ax, bx;
    genvar i, j;
    generate
        for (i = 0; i < 4; i = i + 1) begin : g_dig
            wire a_sg = p8m && (i == 3);
            wire b_sg = (p8m && (i == 3)) || (p4m && (i % 2 == 1)) || p2m;
            assign ax[3*i +: 3] = {a_sg & a[2*i+1], a[2*i+1:2*i]};
            assign bx[3*i +: 3] = {b_sg & b[2*i+1], b[2*i+1:2*i]};
        end
    endgenerate

    // 16 bricks: bp[(4i + j)*5 +: 5] = ax_i * bx_j, 5-bit signed (range [-6, 9])
    wire [79:0] bp;
    generate
        for (i = 0; i < 4; i = i + 1) begin : g_row
            for (j = 0; j < 4; j = j + 1) begin : g_col
                wire signed [4:0] prd = $signed(ax[3*i +: 3]) * $signed(bx[3*j +: 3]);
                assign bp[(4*i + j)*5 +: 5] = prd;
            end
        end
    endgenerate

    // brick (i, j) sign-extended to 16 bits
    function signed [15:0] bk;
        input [79:0] v;
        input integer fi, fj;
        bk = {{11{v[(4*fi + fj)*5 + 4]}}, v[(4*fi + fj)*5 +: 5]};
    endfunction

    // P8 tree: all 16 bricks with shift 4^(i+j); exact modulo 2^16, and a * b fits 16 bits
    reg signed [15:0] s8;
    integer ii, jj;
    always @(*) begin
        s8 = 16'sd0;
        for (ii = 0; ii < 4; ii = ii + 1)
            for (jj = 0; jj < 4; jj = jj + 1)
                s8 = s8 + (bk(bp, ii, jj) <<< (2 * (ii + jj)));
    end

    // P4 tree: within-nibble bricks; lane L = b(2L,2L) + 4 (b(2L,2L+1) + b(2L+1,2L)) + 16 b(2L+1,2L+1)
    wire signed [15:0] lane4_0 = bk(bp, 0, 0) + ((bk(bp, 0, 1) + bk(bp, 1, 0)) <<< 2) + (bk(bp, 1, 1) <<< 4);
    wire signed [15:0] lane4_1 = bk(bp, 2, 2) + ((bk(bp, 2, 3) + bk(bp, 3, 2)) <<< 2) + (bk(bp, 3, 3) <<< 4);
    wire signed [15:0] s4      = lane4_0 + lane4_1;

    // P2 tree: the four diagonal bricks
    wire signed [15:0] s2 = (bk(bp, 0, 0) + bk(bp, 1, 1)) + (bk(bp, 2, 2) + bk(bp, 3, 3));

    always @(*) begin
        case (prec)
            2'b00:   p = s8;
            2'b01:   p = s4;
            2'b10:   p = s2;
            default: p = 16'sd0;
        endcase
    end
endmodule
`default_nettype wire
