`default_nettype none
// mul_trunc - TRUNCt unsigned approximate core, 8 x 8 -> 16 bits (Project 3, docs/ax/cores.md 2).
//
// The exact partial-product array with every bit in result columns below T dropped, plus the
// constant compensation COMP = C_T = round(E[dropped bits]) for operands uniform over 0..255:
//     p = sum over i, j with i + j >= T of (x_i AND y_j) 2^(i + j)  +  C_T
// The array is written out row by row (row i = x_i ? y << i : 0) and each row is masked to the
// columns >= T, so synthesis removes the dropped partial-product bits and their adders; writing
// x * y and masking the result would keep the full multiplier.
// A zero operand is handled by the sign-magnitude wrapper (mul_sm, zero rule), not here.
// T = 0 (AXM_TRUNC0, an exact area control): every column kept and COMP = 0, so p = x * y built
// from this same row structure.
module mul_trunc #(
    parameter T = 4
) (
    input  wire [7:0]  x,
    input  wire [7:0]  y,
    output wire [15:0] p
);
    // C_T computed offline (ml/ax/cores.trunc_comp): 49/4, 321/4, 1793/4 rounded
    localparam [15:0] COMP = (T == 0) ? 16'd0 : (T == 4) ? 16'd12 : (T == 6) ? 16'd80 : 16'd448;
    // columns kept: T and above
    localparam [15:0] KEEP = ~((16'd1 << T) - 16'd1);

    generate
        if (T != 0 && T != 4 && T != 6 && T != 8) begin : g_bad_t
            unsupported_TRUNC_T_must_be_0_4_6_or_8 u_stop ();
        end
    endgenerate

    wire [16*8-1:0] rows;
    genvar i;
    generate
        for (i = 0; i < 8; i = i + 1) begin : g_row
            wire [15:0] r = {8'd0, (x[i] ? y : 8'd0)} << i;
            assign rows[i*16 +: 16] = r & KEEP;
        end
    endgenerate

    // At most 16,384 + 448 for the operands the wrapper gives (0..128); 16 bits for any 8-bit pair.
    assign p = rows[0*16 +: 16] + rows[1*16 +: 16] + rows[2*16 +: 16] + rows[3*16 +: 16]
             + rows[4*16 +: 16] + rows[5*16 +: 16] + rows[6*16 +: 16] + rows[7*16 +: 16] + COMP;
endmodule
`default_nettype wire
