// SiCore-TokenGenTile: PreLMNorm (L1ShiftNorm4) -> W2A8 LM-Head -> Shift-Temp Sampler -> AutoReg KV/RoPE FSM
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
    // Stage 0: Zero-Mul/Div/Sqrt Pre-LM Norm (L1ShiftNorm4)
    logic signed [7:0] h_in [0:3];
    logic [8:0]        ah [0:3];
    logic [9:0]        l1_sum;
    logic signed [7:0] hn_c [0:3];
    logic signed [7:0] hn_r [0:3];

    function automatic logic signed [7:0] l1_lane_norm(
        input logic signed [7:0] xv,
        input logic [9:0]        den10
    );
        logic signed [15:0] x16, base, qtr, refv;
        logic [3:0] msb;
        logic half_bit;
        if (den10 == 10'd0) begin
            l1_lane_norm = 8'sd0;
        end else begin
            x16 = {xv[7], xv, 7'b0000000};
            if      (den10[9]) begin msb = 4'd9; half_bit = den10[8]; end
            else if (den10[8]) begin msb = 4'd8; half_bit = den10[7]; end
            else if (den10[7]) begin msb = 4'd7; half_bit = den10[6]; end
            else if (den10[6]) begin msb = 4'd6; half_bit = den10[5]; end
            else if (den10[5]) begin msb = 4'd5; half_bit = den10[4]; end
            else if (den10[4]) begin msb = 4'd4; half_bit = den10[3]; end
            else if (den10[3]) begin msb = 4'd3; half_bit = den10[2]; end
            else if (den10[2]) begin msb = 4'd2; half_bit = den10[1]; end
            else if (den10[1]) begin msb = 4'd1; half_bit = den10[0]; end
            else               begin msb = 4'd0; half_bit = 1'b0;     end
            base = x16 >>> msb;
            qtr  = half_bit ? (x16 >>> (msb + 4'd2)) : 16'sd0;
            refv = base - qtr;
            if (refv > 16'sd127)       l1_lane_norm = 8'sd127;
            else if (refv < -16'sd128) l1_lane_norm = -8'sd128;
            else                       l1_lane_norm = refv[7:0];
        end
    endfunction

    always_comb begin
        for (int i = 0; i < 4; i = i + 1) begin
            logic signed [8:0] h9;
            h_in[i] = h_in_flat[i*8 +: 8];
            h9      = {h_in[i][7], h_in[i]};
            ah[i]   = h_in[i][7] ? (-h9) : h9;
        end
        l1_sum = {1'b0, ah[0]} + {1'b0, ah[1]} + {1'b0, ah[2]} + {1'b0, ah[3]};
        for (int i = 0; i < 4; i = i + 1)
            hn_c[i] = l1_lane_norm(h_in[i], l1_sum);
    end

    // Stage 1: 4x4 Zero-Multiplier W2A8 LM-Head Logit Projection
    logic [1:0]         w_reg [0:3][0:3];
    logic signed [7:0]  act_pipe [0:3][0:3];
    logic signed [15:0] psum_pipe [0:3][0:3];
    logic signed [7:0]  logit_r [0:3];

    function automatic logic signed [15:0] w2a8_term(
        input logic [1:0]        w2,
        input logic              is_w2,
        input logic signed [7:0] a
    );
        logic signed [15:0] a16;
        a16 = {{8{a[7]}}, a};
        case (w2)
            2'b01:   w2a8_term = a16;
            2'b11:   w2a8_term = -a16;
            2'b10:   w2a8_term = is_w2 ? (a16 <<< 1) : 16'sd0;
            default: w2a8_term = 16'sd0;
        endcase
    endfunction

    // Stage 2: LFSR16 + TempJitterSampler4 + AutoRegKvCtrl
    logic [1:0]        win_id_c;
    logic signed [7:0] win_score_c;

    always_comb begin
        for (int c = 0; c < 4; c = c + 1)
            logit_flat[c*8 +: 8] = logit_r[c];
    end

    temp_jitter_sampler4 u_samp (
        .logits_flat(logit_flat),
        .temp_sel(temp_sel),
        .rng16(rng16_q),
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
                    logic signed [15:0] pin;
                    ain = (c == 0) ? hn_r[r] : act_pipe[r][c-1];
                    pin = (r == 0) ? 16'sd0  : psum_pipe[r-1][c];
                    act_pipe[r][c]  <= ain;
                    psum_pipe[r][c] <= pin + w2a8_term(w_reg[r][c], w2_mode, ain);
                end
            end
            for (int c = 0; c < 4; c = c + 1)
                logit_r[c] <= psum_pipe[3][c][10:3];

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
