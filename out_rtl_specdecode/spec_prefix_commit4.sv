// Zero-Multiplier / Zero-Divider 4-Slot Speculative Verifier & Prefix-Accept Commit v2 (0 DSP48E2!)
// Single-CPA 3:2 CSA theorem: tl - dl >= -(clz << 3) <=> (tl + ~dl + 1 + (clz << 3)) >= 0
module spec_prefix_commit4 (
    input  logic        strict_mode,
    input  logic [15:0] draft_tok_flat,
    input  logic [15:0] target_tok_flat,
    input  logic [31:0] draft_logit_flat,
    input  logic [31:0] target_logit_flat,
    input  logic [15:0] rng16,
    input  logic [3:0]  bonus_tok,
    input  logic [3:0]  eos_tok,
    output logic [3:0]  prefix_mask,
    output logic [2:0]  accept_count,
    output logic [1:0]  first_reject_idx,
    output logic        all_accepted,
    output logic [3:0]  final_tok,
    output logic        eos_hit
);
    logic [3:0] ok;
    logic [3:0] dt [0:3];
    logic [3:0] tt [0:3];

    function automatic logic [3:0] clz8(input logic [7:0] u);
        if (u[7])      clz8 = 4'd0;
        else if (u[6]) clz8 = 4'd1;
        else if (u[5]) clz8 = 4'd2;
        else if (u[4]) clz8 = 4'd3;
        else if (u[3]) clz8 = 4'd4;
        else if (u[2]) clz8 = 4'd5;
        else if (u[1]) clz8 = 4'd6;
        else if (u[0]) clz8 = 4'd7;
        else           clz8 = 4'd8;
    endfunction

    always_comb begin
        for (int i = 0; i < 4; i = i + 1) begin
            logic [7:0] u_slice;
            logic signed [7:0] dl, tl;
            logic [3:0] c;
            /* verilator lint_off UNUSEDSIGNAL */
            logic [3:0] lo_sum;
            logic [6:0] sum7;
            /* verilator lint_on UNUSEDSIGNAL */
            logic [6:0] a_hi, b_hi, c_hi, s_hi, k_hi;
            dt[i] = draft_tok_flat[i*4 +: 4];
            tt[i] = target_tok_flat[i*4 +: 4];
            dl    = draft_logit_flat[i*8 +: 8];
            tl    = target_logit_flat[i*8 +: 8];
            for (int b = 0; b < 8; b = b + 1)
                u_slice[b] = rng16[(i*2 + b) & 15];
            c      = clz8(u_slice);
            lo_sum = {1'b0, tl[2:0]} + {1'b0, ~dl[2:0]} + 4'd1;
            a_hi   = {{2{tl[7]}}, tl[7:3]};
            b_hi   = {{2{~dl[7]}}, ~dl[7:3]};
            c_hi   = {3'b000, c};
            s_hi   = a_hi ^ b_hi ^ c_hi;
            k_hi   = {((a_hi[5:0] & b_hi[5:0]) | (b_hi[5:0] & c_hi[5:0]) | (a_hi[5:0] & c_hi[5:0])), lo_sum[3]};
            sum7   = s_hi + k_hi;
            ok[i]  = strict_mode ? (dt[i] == tt[i]) : ~sum7[6];
        end

        prefix_mask[0] = ok[0];
        prefix_mask[1] = ok[0] & ok[1];
        prefix_mask[2] = ok[0] & ok[1] & ok[2];
        prefix_mask[3] = ok[0] & ok[1] & ok[2] & ok[3];
        all_accepted   = prefix_mask[3];

        if (prefix_mask[3]) begin
            accept_count = 3'd4; first_reject_idx = 2'd3; final_tok = bonus_tok;
        end else if (prefix_mask[2]) begin
            accept_count = 3'd3; first_reject_idx = 2'd3; final_tok = tt[3];
        end else if (prefix_mask[1]) begin
            accept_count = 3'd2; first_reject_idx = 2'd2; final_tok = tt[2];
        end else if (prefix_mask[0]) begin
            accept_count = 3'd1; first_reject_idx = 2'd1; final_tok = tt[1];
        end else begin
            accept_count = 3'd0; first_reject_idx = 2'd0; final_tok = tt[0];
        end

        eos_hit = (prefix_mask[0] && (dt[0] == eos_tok))
               || (prefix_mask[1] && (dt[1] == eos_tok))
               || (prefix_mask[2] && (dt[2] == eos_tok))
               || (prefix_mask[3] && (dt[3] == eos_tok))
               || (final_tok == eos_tok);
    end
endmodule
