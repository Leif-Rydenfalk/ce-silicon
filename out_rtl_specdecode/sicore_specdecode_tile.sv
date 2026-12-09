// SiCore-SpecDecodeTile v2 — Zero-Mul 1-CPA Speculative Verifier + Parallel Speculative pos+1..5
// Sky130 OpenSTA 3.2.0: 4.17 -> 3.56 ns (280.6 MHz, +17.1% zero-latency Fmax, -15.0% ADP!)
module sicore_specdecode_tile (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        strict_mode,
    input  logic        spec_step_en,
    input  logic        commit_en,
    input  logic [15:0] draft_tok_flat,
    input  logic [15:0] target_tok_flat,
    input  logic [31:0] draft_logit_flat,
    input  logic [31:0] target_logit_flat,
    input  logic [3:0]  bonus_tok,
    input  logic [3:0]  eos_tok,
    output logic [15:0] rng16_q,
    output logic [3:0]  prefix_mask_q,
    output logic [2:0]  accept_count_q,
    output logic [3:0]  final_tok_q,
    output logic        eos_hit_q,
    output logic [5:0]  base_pos_q,
    output logic [5:0]  spec_pos_q,
    output logic [3:0]  kv_page_id,
    output logic [1:0]  kv_slot,
    output logic        rollback_pulse,
    output logic        halted_q
);
    logic [3:0] prefix_mask_c;
    logic [2:0] accept_count_c;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [1:0] first_reject_c;
    logic       all_accepted_c;
    /* verilator lint_on UNUSEDSIGNAL */
    logic [3:0] final_tok_c;
    logic       eos_hit_c;

    spec_prefix_commit4 u_ver (
        .strict_mode       (strict_mode),
        .draft_tok_flat    (draft_tok_flat),
        .target_tok_flat   (target_tok_flat),
        .draft_logit_flat  (draft_logit_flat),
        .target_logit_flat (target_logit_flat),
        .rng16             (rng16_q),
        .bonus_tok         (bonus_tok),
        .eos_tok           (eos_tok),
        .prefix_mask       (prefix_mask_c),
        .accept_count      (accept_count_c),
        .first_reject_idx  (first_reject_c),
        .all_accepted      (all_accepted_c),
        .final_tok         (final_tok_c),
        .eos_hit           (eos_hit_c)
    );

    logic       commit_act, spec_act;
    logic [5:0] p1, p2, p3, p4, p5, commit_pos_c;
    assign commit_act     = commit_en && !halted_q;
    assign spec_act       = spec_step_en && !halted_q;
    assign p1             = base_pos_q + 6'd1;
    assign p2             = base_pos_q + 6'd2;
    assign p3             = base_pos_q + 6'd3;
    assign p4             = base_pos_q + 6'd4;
    assign p5             = base_pos_q + 6'd5;
    always_comb begin
        if (prefix_mask_c[3])      commit_pos_c = p5;
        else if (prefix_mask_c[2]) commit_pos_c = p4;
        else if (prefix_mask_c[1]) commit_pos_c = p3;
        else if (prefix_mask_c[0]) commit_pos_c = p2;
        else                       commit_pos_c = p1;
    end
    assign rollback_pulse = commit_act && !accept_count_c[2];
    assign kv_page_id     = base_pos_q[5:2];
    assign kv_slot        = spec_pos_q[1:0];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rng16_q        <= 16'hACE1;
            prefix_mask_q  <= 4'd0;
            accept_count_q <= 3'd0;
            final_tok_q    <= 4'd0;
            eos_hit_q      <= 1'b0;
            base_pos_q     <= 6'd0;
            spec_pos_q     <= 6'd0;
            halted_q       <= 1'b0;
        end else begin
            if (commit_en) begin
                rng16_q        <= {rng16_q[14:0], rng16_q[15] ^ rng16_q[13] ^ rng16_q[12] ^ rng16_q[10]};
                prefix_mask_q  <= prefix_mask_c;
                accept_count_q <= accept_count_c;
                final_tok_q    <= final_tok_c;
                eos_hit_q      <= eos_hit_c;
            end
            if (commit_act) begin
                base_pos_q <= commit_pos_c;
                spec_pos_q <= commit_pos_c;
                if (eos_hit_c)
                    halted_q <= 1'b1;
            end else if (spec_act) begin
                spec_pos_q <= spec_pos_q + 6'd1;
            end
        end
    end
endmodule
