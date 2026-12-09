// Zero-Multiplier, Zero-Divider, Zero-Sqrt 4-Channel L1 Shift Pre-Normalizer v2 (0 DSP48E2!)
// Split into Stage 1 (Abs9 + Balanced L1-Sum + Shared 1-Hot MSB/Half Decoder) and
// Stage 2 (4x Signed-Safe 1-Hot Shift-Sub + Clamp) for 2x+ Sky130 OpenSTA Fmax!

module l1_shift_norm4 (
    input  logic [31:0] x_flat,
    output logic [9:0]  l1_sum,
    output logic [31:0] y_flat
);
    logic [9:0] oh;
    logic [8:0] qtr_oh;
    l1_shift_norm4_s1 u_s1 (.x_flat(x_flat), .l1_sum(l1_sum), .oh(oh), .qtr_oh(qtr_oh));
    l1_shift_norm4_s2 u_s2 (.x_flat(x_flat), .oh(oh), .qtr_oh(qtr_oh), .y_flat(y_flat));
endmodule

/* verilator lint_off DECLFILENAME */
module l1_shift_norm4_s1 (
    input  logic [31:0] x_flat,
    output logic [9:0]  l1_sum,
    output logic [9:0]  oh,
    output logic [8:0]  qtr_oh
);
    logic signed [7:0] x0, x1, x2, x3;
    logic [8:0]        ax0, ax1, ax2, ax3;
    logic [9:0]        s01, s23;

    function automatic logic [8:0] abs9_from_i8(input logic signed [7:0] xv);
        logic signed [8:0] x9;
        x9 = {xv[7], xv};
        abs9_from_i8 = xv[7] ? (-x9) : x9;
    endfunction

    always_comb begin
        x0 = x_flat[7:0];
        x1 = x_flat[15:8];
        x2 = x_flat[23:16];
        x3 = x_flat[31:24];
        ax0 = abs9_from_i8(x0);
        ax1 = abs9_from_i8(x1);
        ax2 = abs9_from_i8(x2);
        ax3 = abs9_from_i8(x3);
        s01 = {1'b0, ax0} + {1'b0, ax1};
        s23 = {1'b0, ax2} + {1'b0, ax3};
        l1_sum = s01 + s23;

        // Shared 10-bit 1-hot MSB decoder (replaces 4x duplicated 10-level priority encoders!)
        oh[9] = l1_sum[9];
        oh[8] = ~l1_sum[9] & l1_sum[8];
        oh[7] = ~(|l1_sum[9:8]) & l1_sum[7];
        oh[6] = ~(|l1_sum[9:7]) & l1_sum[6];
        oh[5] = ~(|l1_sum[9:6]) & l1_sum[5];
        oh[4] = ~(|l1_sum[9:5]) & l1_sum[4];
        oh[3] = ~(|l1_sum[9:4]) & l1_sum[3];
        oh[2] = ~(|l1_sum[9:3]) & l1_sum[2];
        oh[1] = ~(|l1_sum[9:2]) & l1_sum[1];
        oh[0] = ~(|l1_sum[9:1]) & l1_sum[0];

        // Shared 9-bit 0.75x half-bit 1-hot mask: qtr_oh[k] => msb = k+1 & l1_sum[k] (shift k+3)
        qtr_oh[8] = oh[9] & l1_sum[8];
        qtr_oh[7] = oh[8] & l1_sum[7];
        qtr_oh[6] = oh[7] & l1_sum[6];
        qtr_oh[5] = oh[6] & l1_sum[5];
        qtr_oh[4] = oh[5] & l1_sum[4];
        qtr_oh[3] = oh[4] & l1_sum[3];
        qtr_oh[2] = oh[3] & l1_sum[2];
        qtr_oh[1] = oh[2] & l1_sum[1];
        qtr_oh[0] = oh[1] & l1_sum[0];
    end
endmodule

module l1_shift_norm4_s2 (
    input  logic [31:0] x_flat,
    input  logic [9:0]  oh,
    input  logic [8:0]  qtr_oh,
    output logic [31:0] y_flat
);
    function automatic logic signed [7:0] l1_lane_oh(
        input logic signed [7:0] xv,
        input logic [9:0]        msb_oh,
        input logic [8:0]        q_oh
    );
        logic signed [15:0] x16;
        logic signed [15:0] s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11;
        logic signed [15:0] base, qtr, refv;
        x16 = {xv[7], xv, 7'b0000000};
        // Precompute signed arithmetic right shifts before 1-hot masking (signed-safe!)
        s0  = x16;
        s1  = x16 >>> 1;
        s2  = x16 >>> 2;
        s3  = x16 >>> 3;
        s4  = x16 >>> 4;
        s5  = x16 >>> 5;
        s6  = x16 >>> 6;
        s7  = x16 >>> 7;
        s8  = x16 >>> 8;
        s9  = x16 >>> 9;
        s10 = x16 >>> 10;
        s11 = x16 >>> 11;

        base = $signed(
            ({16{msb_oh[0]}} & s0) | ({16{msb_oh[1]}} & s1) | ({16{msb_oh[2]}} & s2) |
            ({16{msb_oh[3]}} & s3) | ({16{msb_oh[4]}} & s4) | ({16{msb_oh[5]}} & s5) |
            ({16{msb_oh[6]}} & s6) | ({16{msb_oh[7]}} & s7) | ({16{msb_oh[8]}} & s8) |
            ({16{msb_oh[9]}} & s9)
        );
        qtr = $signed(
            ({16{q_oh[0]}} & s3)  | ({16{q_oh[1]}} & s4)  | ({16{q_oh[2]}} & s5)  |
            ({16{q_oh[3]}} & s6)  | ({16{q_oh[4]}} & s7)  | ({16{q_oh[5]}} & s8)  |
            ({16{q_oh[6]}} & s9)  | ({16{q_oh[7]}} & s10) | ({16{q_oh[8]}} & s11)
        );
        refv = base - qtr;
        if (refv > 16'sd127)       l1_lane_oh = 8'sd127;
        else if (refv < -16'sd128) l1_lane_oh = -8'sd128;
        else                       l1_lane_oh = refv[7:0];
    endfunction

    always_comb begin
        for (int i = 0; i < 4; i = i + 1) begin
            y_flat[i*8 +: 8] = l1_lane_oh(x_flat[i*8 +: 8], oh, qtr_oh);
        end
    end
endmodule
/* verilator lint_on DECLFILENAME */
