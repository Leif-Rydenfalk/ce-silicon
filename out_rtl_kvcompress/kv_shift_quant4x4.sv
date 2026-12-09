// Zero-Multiplier Block-Floating-Point KV Quantizer (4xINT8 -> 4xINT4 + 3b exp, 0 DSP48E2!)
module kv_shift_quant4x4 (
    input  logic [31:0] x_flat,
    output logic [2:0]  exp3,
    output logic [15:0] q_flat
);
    logic [8:0] abs_v [0:3];
    /* verilator lint_off UNUSEDSIGNAL */
    logic [8:0] or_mag;
    /* verilator lint_on UNUSEDSIGNAL */

    always_comb begin
        for (int i = 0; i < 4; i = i + 1) begin
            logic signed [7:0] xv;
            logic signed [8:0] sx;
            xv = x_flat[i*8 +: 8];
            sx = {xv[7], xv};
            abs_v[i] = xv[7] ? (-sx) : sx;
        end
        or_mag = abs_v[0] | abs_v[1] | abs_v[2] | abs_v[3];

        if (|or_mag[8:6])      exp3 = 3'd4;
        else if (or_mag[5])    exp3 = 3'd3;
        else if (or_mag[4])    exp3 = 3'd2;
        else if (or_mag[3])    exp3 = 3'd1;
        else                   exp3 = 3'd0;

        for (int i = 0; i < 4; i = i + 1) begin
            logic signed [7:0] xv;
            logic signed [7:0] sh;
            xv = x_flat[i*8 +: 8];
            sh = xv >>> exp3;
            if (sh > 8'sd7)       q_flat[i*4 +: 4] = 4'sd7;
            else if (sh < -8'sd7) q_flat[i*4 +: 4] = -4'sd7;
            else                  q_flat[i*4 +: 4] = sh[3:0];
        end
    end
endmodule
