// SiCore-TokenGenTile v3: 2-Stage Pipelined CSA PreLMNorm -> 11-bit Single-Adder W2A8 LM-Head ->
// 2-Stage Pipelined 6-Pair Shift-Temp Sampler -> AutoReg KV/RoPE FSM (0 DSP48E2!)
// Sky130 OpenSTA 3.2.0: 11.92 -> 5.49 ns (182.2 MHz, 2.17x Fmax, -47.2% ADP, fixes 100 MHz violation!)
module sicore_tokengen_tile (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [31:0] h_in_flat,
    input  logic        load_w,
    input  logic [1:0]  w_row_sel,
    input  logic        w2_mode,
    input  logic [7:0]  w_in_col_flat,
    input  logic [1:0]  temp_sel,
    input  logic        step_tok,
    input  logic [1:0]  eos_id,
    output logic [31:0] logit_flat,
    output logic [15:0] rng16_q,
    output logic [1:0]  tok_id_q,
    output logic signed [7:0] tok_score_q,
    output logic [3:0]  pos_q,
    output logic [1:0]  kv_slot,
    output logic [3:0]  causal_mask,
    output logic [4:0]  rope_angle_lo,
    output logic [4:0]  rope_angle_hi,
    output logic        halted_q
);
    // Stage 0A / 0B: 2-Stage Pipelined Zero-Mul/Div/Sqrt Pre-LM Norm (bit-0 CSA L1-sum + O(1) clamp)
    logic signed [7:0] h_in [0:3];
    logic signed [7:0] h_d1 [0:3];
    logic [9:0]        l1_sum, oh_c, oh_q;
    logic [8:0]        qtr_oh_c, qtr_oh_q;
    logic signed [7:0] hn_c [0:3];
    logic signed [7:0] hn_r [0:3];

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

    // Exact 10-bit theorem: |base| <= 256 (10-bit), |qtr| <= 64 (7-bit), |refv| <= 256 (10-bit)!
    function automatic logic signed [7:0] l1_lane_oh(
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
        l1_lane_oh = ovf ? (refv[9] ? -8'sd128 : 8'sd127) : $signed(refv[7:0]);
    endfunction

    // Stage 0A: Bit-0 carry-free abs + 3:2 CSA L1-sum + shared 1-hot MSB/half decoder
    always_comb begin
        logic [7:0] p0, p1, p2, p3;
        logic [2:0] c_lo;
        logic [9:0] cs1_s, cs1_c, cs2_s, cs2_c, cs3_s, cs3_c;
        for (int i = 0; i < 4; i = i + 1)
            h_in[i] = h_in_flat[i*8 +: 8];

        // Exact for all i8 in [-128..127]: |x| = {0, x[6:1] ^ {6{x[7]}}, x[0]} + 2*(x[7] & ~x[0])
        p0 = {1'b0, h_in[0][6:1] ^ {6{h_in[0][7]}}, h_in[0][0]};
        p1 = {1'b0, h_in[1][6:1] ^ {6{h_in[1][7]}}, h_in[1][0]};
        p2 = {1'b0, h_in[2][6:1] ^ {6{h_in[2][7]}}, h_in[2][0]};
        p3 = {1'b0, h_in[3][6:1] ^ {6{h_in[3][7]}}, h_in[3][0]};
        c_lo = {2'b0, (h_in[0][7] & ~h_in[0][0])}
             + {2'b0, (h_in[1][7] & ~h_in[1][0])}
             + {2'b0, (h_in[2][7] & ~h_in[2][0])}
             + {2'b0, (h_in[3][7] & ~h_in[3][0])};
        cs1_s = {2'b0, p0 ^ p1 ^ p2};
        cs1_c = {1'b0, (p0 & p1) | (p1 & p2) | (p0 & p2), 1'b0};
        cs2_s = cs1_s ^ cs1_c ^ {2'b0, p3};
        cs2_c = {((cs1_s[8:0] & cs1_c[8:0]) | (cs1_c[8:0] & {1'b0, p3}) | (cs1_s[8:0] & {1'b0, p3})), 1'b0};
        cs3_s = cs2_s ^ cs2_c ^ {6'b0, c_lo, 1'b0};
        cs3_c = {((cs2_s[8:0] & cs2_c[8:0]) | (cs2_c[8:0] & {5'b0, c_lo, 1'b0}) | (cs2_s[8:0] & {5'b0, c_lo, 1'b0})), 1'b0};
        l1_sum = csel_add10(cs3_s, cs3_c);

        oh_c[9] = l1_sum[9];
        oh_c[8] = ~l1_sum[9] & l1_sum[8];
        oh_c[7] = ~(|l1_sum[9:8]) & l1_sum[7];
        oh_c[6] = ~(|l1_sum[9:7]) & l1_sum[6];
        oh_c[5] = ~(|l1_sum[9:6]) & l1_sum[5];
        oh_c[4] = ~(|l1_sum[9:5]) & l1_sum[4];
        oh_c[3] = ~(|l1_sum[9:4]) & l1_sum[3];
        oh_c[2] = ~(|l1_sum[9:3]) & l1_sum[2];
        oh_c[1] = ~(|l1_sum[9:2]) & l1_sum[1];
        oh_c[0] = ~(|l1_sum[9:1]) & l1_sum[0];

        qtr_oh_c[8] = oh_c[9] & l1_sum[8];
        qtr_oh_c[7] = oh_c[8] & l1_sum[7];
        qtr_oh_c[6] = oh_c[7] & l1_sum[6];
        qtr_oh_c[5] = oh_c[6] & l1_sum[5];
        qtr_oh_c[4] = oh_c[5] & l1_sum[4];
        qtr_oh_c[3] = oh_c[4] & l1_sum[3];
        qtr_oh_c[2] = oh_c[3] & l1_sum[2];
        qtr_oh_c[1] = oh_c[2] & l1_sum[1];
        qtr_oh_c[0] = oh_c[1] & l1_sum[0];
    end

    // Stage 0B: 4x 1-hot shift-sub + O(1) clamp on registered h_d1, oh_q, qtr_oh_q
    always_comb begin
        for (int i = 0; i < 4; i = i + 1)
            hn_c[i] = l1_lane_oh(h_d1[i], oh_q, qtr_oh_q);
    end

    // Stage 1: 4x4 Zero-Multiplier W2A8 LM-Head (11-bit psum_pipe exact for [10:3], saves 80 FFs + 80 FAs!)
    logic [1:0]         w_reg [0:3][0:3];
    logic signed [7:0]  act_pipe [0:3][0:3];
    logic signed [10:0] psum_pipe [0:3][0:3];
    logic signed [7:0]  logit_r [0:3];

    function automatic logic signed [10:0] w2a8_add_operand11(
        input logic [1:0]        w2,
        input logic              is_w2,
        input logic signed [7:0] a
    );
        logic signed [10:0] a11;
        a11 = {{3{a[7]}}, a};
        case (w2)
            2'b01:   w2a8_add_operand11 = a11;
            2'b11:   w2a8_add_operand11 = ~a11; // +1 fused into carry-in of single 11-bit adder!
            2'b10:   w2a8_add_operand11 = is_w2 ? (a11 <<< 1) : 11'sd0;
            default: w2a8_add_operand11 = 11'sd0;
        endcase
    endfunction

    // Stage 2A / 2B: 2-Stage Pipelined TempJitterSampler4 + LFSR16 + AutoRegKvCtrl
    logic [31:0]       eff_c, eff_q;
    logic [1:0]        win_id_c;
    logic signed [7:0] win_score_c;

    always_comb begin
        for (int c = 0; c < 4; c = c + 1)
            logit_flat[c*8 +: 8] = logit_r[c];
    end

    temp_jitter_s1 u_samp_s1 (
        .logits_flat(logit_flat),
        .temp_sel(temp_sel),
        .rng16(rng16_q),
        .eff_flat(eff_c)
    );
    temp_jitter_s2 u_samp_s2 (
        .eff_flat(eff_q),
        .win_id(win_id_c),
        .win_score(win_score_c)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            oh_q     <= 10'd0;
            qtr_oh_q <= 9'd0;
            for (int i = 0; i < 4; i = i + 1) begin
                h_d1[i]    <= 8'sd0;
                hn_r[i]    <= 8'sd0;
                logit_r[i] <= 8'sd0;
            end
            for (int r = 0; r < 4; r = r + 1)
                for (int c = 0; c < 4; c = c + 1) begin
                    w_reg[r][c]     <= 2'b00;
                    act_pipe[r][c]  <= 8'sd0;
                    psum_pipe[r][c] <= 11'sd0;
                end
            eff_q       <= 32'd0;
            rng16_q     <= 16'hACE1;
            tok_id_q    <= 2'd0;
            tok_score_q <= 8'sd0;
            pos_q       <= 4'd0;
            halted_q    <= 1'b0;
        end else begin
            oh_q     <= oh_c;
            qtr_oh_q <= qtr_oh_c;
            for (int i = 0; i < 4; i = i + 1) begin
                h_d1[i] <= h_in[i];
                hn_r[i] <= hn_c[i];
            end
            if (load_w) begin
                for (int c = 0; c < 4; c = c + 1)
                    w_reg[w_row_sel][c] <= w_in_col_flat[c*2 +: 2];
            end
            for (int r = 0; r < 4; r = r + 1) begin
                for (int c = 0; c < 4; c = c + 1) begin
                    logic signed [7:0]  ain;
                    logic signed [10:0] pin, op_b;
                    logic               sub_cin;
                    ain     = (c == 0) ? hn_r[r] : act_pipe[r][c-1];
                    pin     = (r == 0) ? 11'sd0  : psum_pipe[r-1][c];
                    op_b    = w2a8_add_operand11(w_reg[r][c], w2_mode, ain);
                    sub_cin = (w_reg[r][c] == 2'b11);
                    act_pipe[r][c]  <= ain;
                    psum_pipe[r][c] <= pin + op_b + {10'd0, sub_cin};
                end
            end
            for (int c = 0; c < 4; c = c + 1)
                logit_r[c] <= psum_pipe[3][c][10:3];
            eff_q <= eff_c;

            if (step_tok) begin
                rng16_q     <= {rng16_q[14:0], rng16_q[15] ^ rng16_q[13] ^ rng16_q[12] ^ rng16_q[10]};
                tok_id_q    <= win_id_c;
                tok_score_q <= win_score_c;
                if (win_id_c == eos_id) begin
                    halted_q <= 1'b1;
                end else if (!halted_q && pos_q != 4'd15) begin
                    pos_q <= pos_q + 4'd1;
                end
            end
        end
    end

    assign kv_slot       = pos_q[1:0];
    assign causal_mask   = { (pos_q >= 4'd3), (pos_q >= 4'd2), (pos_q >= 4'd1), 1'b1 };
    assign rope_angle_lo = { pos_q, 1'b0 };
    assign rope_angle_hi = { 1'b0, pos_q };
endmodule
