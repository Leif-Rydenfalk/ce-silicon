// Self-checking testbench for SiCore-SpecDecodeTile (Icarus Verilog 13.0 & Verilator 5.054)
module tb_sicore_specdecode_tile;
    logic        clk, rst_n, strict_mode, spec_step_en, commit_en;
    logic [15:0] draft_tok_flat, target_tok_flat, rng16_q;
    logic [31:0] draft_logit_flat, target_logit_flat;
    logic [3:0]  bonus_tok, eos_tok, prefix_mask_q, final_tok_q, kv_page_id;
    logic [2:0]  accept_count_q;
    logic [5:0]  base_pos_q, spec_pos_q;
    logic [1:0]  kv_slot;
    logic        eos_hit_q, rollback_pulse, halted_q;

    sicore_specdecode_tile dut (.*);

    task automatic tick();
        begin
            clk = 1'b0; #5;
            clk = 1'b1; #5;
            clk = 1'b0; #5;
        end
    endtask

    initial begin
        clk = 0; rst_n = 0; strict_mode = 1; spec_step_en = 0; commit_en = 0;
        draft_tok_flat = 16'd0; target_tok_flat = 16'd0;
        draft_logit_flat = 32'd0; target_logit_flat = 32'd0;
        bonus_tok = 4'd12; eos_tok = 4'd15;
        tick();
        rst_n = 1;

        // 1) Draft 4 speculative tokens -> spec_pos 0 -> 4
        spec_step_en = 1;
        repeat (4) tick();
        spec_step_en = 0;
        if (spec_pos_q !== 6'd4 || base_pos_q !== 6'd0) begin
            $display("FAIL: draft ptr mismatch"); $fatal(1);
        end

        // 2) Greedy verify (ok=1011 -> accept_count=2, final_tok=9, rollback 4 -> 3!)
        draft_tok_flat  = {4'd10, 4'd7, 4'd6, 4'd3};
        target_tok_flat = {4'd10, 4'd9, 4'd6, 4'd3};
        commit_en = 1;
        #1;
        if (!rollback_pulse) begin $display("FAIL: rollback_pulse missing"); $fatal(1); end
        tick();
        commit_en = 0;
        if (accept_count_q !== 3'd2 || final_tok_q !== 4'd9 || base_pos_q !== 6'd3 || spec_pos_q !== 6'd3) begin
            $display("FAIL: round1 acc=%d fin=%d base=%d spec=%d", accept_count_q, final_tok_q, base_pos_q, spec_pos_q);
            $fatal(1);
        end

        // 3) Stochastic log2 verify (target_logit > draft_logit on all 4 -> accept_count=4, bonus=<EOS>=15, 3->8 & HALT!)
        strict_mode = 0;
        draft_logit_flat  = {8'sd0, 8'sd32, 8'sd8, -8'sd8};
        target_logit_flat = {8'sd4, 8'sd36, 8'sd12, -8'sd4};
        bonus_tok = 4'd15;
        commit_en = 1;
        tick();
        commit_en = 0;
        if (accept_count_q !== 3'd4 || base_pos_q !== 6'd8 || !halted_q) begin
            $display("FAIL: round2 acc=%d base=%d halt=%b", accept_count_q, base_pos_q, halted_q);
            $fatal(1);
        end

        $display("PASS: SiCore-SpecDecodeTile (Greedy Rollback 4->3 acc=2 fin=9 | Log2 All-4 +5->8 HALT=1)!");
        $finish;
    end
endmodule
