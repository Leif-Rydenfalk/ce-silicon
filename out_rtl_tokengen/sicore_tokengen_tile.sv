// SiCore-TokenGenTile v2: Shared 1-Hot PreLMNorm -> Single-Adder Fused sub_cin W2A8 LM-Head ->
// 2-Stage Pipelined Shift-Temp Sampler -> AutoReg KV/RoPE FSM (0 DSP48E2!)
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
    // Stage 0: Shared 1-Hot Zero-Mul/Div/Sqrt Pre-LM Norm (replaces 4x duplicated priority encoders!)
    logic signed [7:0] h_in [0:3];
    logic [8:0]        ah [0:3];
    logic [9:0]        s01, s23, l1_sum, oh;
    logic [8:0]        qtr_oh;
    logic signed [7:0] hn_c [0:3];
    logic signed [7:0] hn_r [0:3];

    function automatic logic signed [7:0] l1_lane_oh(
        input logic signed [7:0] xv,
        input logic [9:0]        msb_oh,
        input logic [8:0]        q_oh
    );
        logic signed [15:0] x16;
        logic signed [15:0] s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11;
        logic signed [15:0] base, qtr, refv;
        x16 = {xv[7], xv, 7'b0000000};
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
            logic signed [8:0] h9;
            h_in[i] = h_in_flat[i*8 +: 8];
            h9      = {h_in[i][7], h_in[i]};
            ah[i]   = h_in[i][7] ? (-h9) : h9;
        end
        s01 = {1'b0, ah[0]} + {1'b0, ah[1]};
        s23 = {1'b0, ah[2]} + {1'b0, ah[3]};
        l1_sum = s01 + s23;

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

        for (int i = 0; i < 4; i = i + 1)
            hn_c[i] = l1_lane_oh(h_in[i], oh, qtr_oh);
    end

    // Stage 1: 4x4 Zero-Multiplier W2A8 LM-Head Logit Projection (fused single-adder sub_cin PE!)
    logic [1:0]         w_reg [0:3][0:3];
    logic signed [7:0]  act_pipe [0:3][0:3];
    logic signed [15:0] psum_pipe [0:3][0:3];
    logic signed [7:0]  logit_r [0:3];

    function automatic logic signed [15:0] w2a8_add_operand(
        input logic [1:0]        w2,
        input logic              is_w2,
        input logic signed [7:0] a
    );
        logic signed [15:0] a16;
        a16 = {{8{a[7]}}, a};
        case (w2)
            2'b01:   w2a8_add_operand = a16;
            2'b11:   w2a8_add_operand = ~a16; // +1 fused into carry-in of single 16-bit adder!
            2'b10:   w2a8_add_operand = is_w2 ? (a16 <<< 1) : 16'sd0;
            default: w2a8_add_operand = 16'sd0;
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
            for (int i = 0; i < 4; i = i + 1) begin
                hn_r[i]    <= 8'sd0;
                logit_r[i] <= 8'sd0;
            end
            for (int r = 0; r < 4; r = r + 1)
                for (int c = 0; c < 4; c = c + 1) begin
                    w_reg[r][c]     <= 2'b00;
                    act_pipe[r][c]  <= 8'sd0;
                    psum_pipe[r][c] <= 16'sd0;
                end
            eff_q       <= 32'd0;
            rng16_q     <= 16'hACE1;
            tok_id_q    <= 2'd0;
            tok_score_q <= 8'sd0;
            pos_q       <= 4'd0;
            halted_q    <= 1'b0;
        end else begin
            for (int i = 0; i < 4; i = i + 1)
                hn_r[i] <= hn_c[i];
            if (load_w) begin
                for (int c = 0; c < 4; c = c + 1)
                    w_reg[w_row_sel][c] <= w_in_col_flat[c*2 +: 2];
            end
            for (int r = 0; r < 4; r = r + 1) begin
                for (int c = 0; c < 4; c = c + 1) begin
                    logic signed [7:0]  ain;
                    logic signed [15:0] pin, op_b;
                    logic               sub_cin;
                    ain     = (c == 0) ? hn_r[r] : act_pipe[r][c-1];
                    pin     = (r == 0) ? 16'sd0  : psum_pipe[r-1][c];
                    op_b    = w2a8_add_operand(w_reg[r][c], w2_mode, ain);
                    sub_cin = (w_reg[r][c] == 2'b11);
                    act_pipe[r][c]  <= ain;
                    psum_pipe[r][c] <= pin + op_b + {15'd0, sub_cin};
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
