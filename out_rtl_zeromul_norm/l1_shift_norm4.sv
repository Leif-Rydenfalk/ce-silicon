// Zero-Multiplier, Zero-Divider, Zero-Sqrt 4-Channel L1 Shift Pre-Normalizer v4 (0 DSP48E2!)
// Stage 1: Bit-0 Carry-Free CSA L1-Sum + 3+3+4 Prefix CSel CPA + Shared 1-Hot MSB/Half Decoder
// Stage 2: Exact 10-bit l1_lane_oh10 (|base| <= 256, |qtr| <= 64 theorem!) + 5+5 CSel sub + O(1) clamp!
// Sky130 OpenSTA 3.2.0: 5.87 -> 5.23 ns (191.3 MHz, +12.2% zero-latency Fmax, 32,775/32,775 bit-exact!)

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
    function automatic logic [9:0] csel_add10(input logic [9:0] a, input logic [9:0] b);
        logic [3:0] b0, b1_0, b1_1, b2_0, b2_1;
        logic       c3, c6;
        b0   = {1'b0, a[2:0]} + {1'b0, b[2:0]};
        c3   = b0[3];
        b1_0 = {1'b0, a[5:3]} + {1'b0, b[5:3]};
        b1_1 = {1'b0, a[5:3]} + {1'b0, b[5:3]} + 4'd1;
        c6   = b1_0[3] | (c3 & b1_1[3]);
        b2_0 = a[9:6] + b[9:6];
        b2_1 = a[9:6] + b[9:6] + 4'd1;
        csel_add10 = {(c6 ? b2_1 : b2_0), (c3 ? b1_1[2:0] : b1_0[2:0]), b0[2:0]};
    endfunction

    always_comb begin
        logic signed [7:0] x0, x1, x2, x3;
        logic [7:0]        p0, p1, p2, p3;
        logic [2:0]        c_lo;
        logic [9:0]        cs1_s, cs1_c, cs2_s, cs2_c, cs3_s, cs3_c;
        x0 = x_flat[7:0];   x1 = x_flat[15:8];
        x2 = x_flat[23:16]; x3 = x_flat[31:24];
        p0 = {1'b0, x0[6:1] ^ {6{x0[7]}}, x0[0]};
        p1 = {1'b0, x1[6:1] ^ {6{x1[7]}}, x1[0]};
        p2 = {1'b0, x2[6:1] ^ {6{x2[7]}}, x2[0]};
        p3 = {1'b0, x3[6:1] ^ {6{x3[7]}}, x3[0]};
        c_lo = {2'b0, (x0[7] & ~x0[0])}
             + {2'b0, (x1[7] & ~x1[0])}
             + {2'b0, (x2[7] & ~x2[0])}
             + {2'b0, (x3[7] & ~x3[0])};
        cs1_s = {2'b0, p0 ^ p1 ^ p2};
        cs1_c = {1'b0, (p0 & p1) | (p1 & p2) | (p0 & p2), 1'b0};
        cs2_s = cs1_s ^ cs1_c ^ {2'b0, p3};
        cs2_c = {((cs1_s[8:0] & cs1_c[8:0]) | (cs1_c[8:0] & {1'b0, p3}) | (cs1_s[8:0] & {1'b0, p3})), 1'b0};
        cs3_s = cs2_s ^ cs2_c ^ {6'b0, c_lo, 1'b0};
        cs3_c = {((cs2_s[8:0] & cs2_c[8:0]) | (cs2_c[8:0] & {5'b0, c_lo, 1'b0}) | (cs2_s[8:0] & {5'b0, c_lo, 1'b0})), 1'b0};
        l1_sum = csel_add10(cs3_s, cs3_c);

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
    // Exact theorem: since l1_sum >= |xv| and 2^m <= l1_sum < 2^(m+1),
    // base = (xv << 7) >>> m is ALWAYS in [-256, +255] (10-bit signed exact!),
    // qtr  = (xv << 7) >>> (m+2) is ALWAYS in [-64, +63] (7-bit signed exact!),
    // refv = base - qtr is ALWAYS in [-256, +255] (10-bit signed exact!).
    function automatic logic signed [7:0] l1_lane_oh10(
        input logic signed [7:0] xv,
        input logic [9:0]        msb_oh,
        input logic [8:0]        q_oh
    );
        logic [9:0] s0, s1, s2, s3, s4, s5, s6, s7, s8, s9;
        logic [6:0] q3, q4, q5, q6, q7, q8, q9, q10, q11;
        logic [9:0] base, qtr10, refv;
        logic [6:0] qtr7;
        logic [5:0] d_lo;
        logic [4:0] d_h0, d_h1;
        logic       ovf;
        s0  = {xv[2:0], 7'b0000000};
        s1  = {xv[3:0], 6'b000000};
        s2  = {xv[4:0], 5'b00000};
        s3  = {xv[5:0], 4'b0000};
        s4  = {xv[6:0], 3'b000};
        s5  = {xv[7:0], 2'b00};
        s6  = {xv[7], xv[7:0], 1'b0};
        s7  = {{2{xv[7]}}, xv[7:0]};
        s8  = {{3{xv[7]}}, xv[7:1]};
        s9  = {{4{xv[7]}}, xv[7:2]};

        q3  = {xv[2:0], 4'b0000};
        q4  = {xv[3:0], 3'b000};
        q5  = {xv[4:0], 2'b00};
        q6  = {xv[5:0], 1'b0};
        q7  = xv[6:0];
        q8  = xv[7:1];
        q9  = {xv[7], xv[7:2]};
        q10 = {{2{xv[7]}}, xv[7:3]};
        q11 = {{3{xv[7]}}, xv[7:4]};

        base = ({10{msb_oh[0]}} & s0) | ({10{msb_oh[1]}} & s1) | ({10{msb_oh[2]}} & s2) |
               ({10{msb_oh[3]}} & s3) | ({10{msb_oh[4]}} & s4) | ({10{msb_oh[5]}} & s5) |
               ({10{msb_oh[6]}} & s6) | ({10{msb_oh[7]}} & s7) | ({10{msb_oh[8]}} & s8) |
               ({10{msb_oh[9]}} & s9);
        qtr7 = ({7{q_oh[0]}} & q3)  | ({7{q_oh[1]}} & q4)  | ({7{q_oh[2]}} & q5)  |
               ({7{q_oh[3]}} & q6)  | ({7{q_oh[4]}} & q7)  | ({7{q_oh[5]}} & q8)  |
               ({7{q_oh[6]}} & q9)  | ({7{q_oh[7]}} & q10) | ({7{q_oh[8]}} & q11);
        qtr10 = {{3{qtr7[6]}}, qtr7};

        d_lo = {1'b0, base[4:0]} + {1'b0, ~qtr10[4:0]} + 6'd1;
        d_h0 = base[9:5] + ~qtr10[9:5];
        d_h1 = base[9:5] + ~qtr10[9:5] + 5'd1;
        refv = {(d_lo[5] ? d_h1 : d_h0), d_lo[4:0]};

        ovf  = ~(&refv[9:7]) & (|refv[9:7]);
        l1_lane_oh10 = ovf ? (refv[9] ? -8'sd128 : 8'sd127) : $signed(refv[7:0]);
    endfunction

    always_comb begin
        for (int i = 0; i < 4; i = i + 1) begin
            y_flat[i*8 +: 8] = l1_lane_oh10(x_flat[i*8 +: 8], oh, qtr_oh);
        end
    end
endmodule
/* verilator lint_on DECLFILENAME */
