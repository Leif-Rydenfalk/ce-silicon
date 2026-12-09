`timescale 1ns/1ps
module tb_sicore_tokengen_tile;
    logic clk = 0, rst_n = 0, load_w = 0, w2_mode = 1, step_tok = 0, halted_q;
    logic [1:0]  w_row_sel = 0, temp_sel = 0, eos_id = 2'd3, tok_id_q, kv_slot;
    logic [7:0]  w_in_col_flat = 0;
    logic [31:0] h_in_flat = 0, logit_flat;
    logic [15:0] rng16_q;
    logic signed [7:0] tok_score_q;
    logic [3:0]  pos_q, causal_mask;
    logic [4:0]  rope_angle_lo, rope_angle_hi;

    sicore_tokengen_tile dut (.*);
    always #5 clk = ~clk;
    task automatic tick(); @(posedge clk); #1; endtask

    logic [1:0] tok1;
    logic [3:0] pos1, mask1;

    initial begin
        rst_n = 0; tick();
        rst_n = 1;

        load_w = 1;
        // w_lm: row0=[-1,1,2,0], row1=[0,0,2,0], row2=[0,0,0,2], row3=[0,0,0,2]
        w_row_sel = 2'd0; w_in_col_flat = {2'b00, 2'b10, 2'b01, 2'b11}; tick();
        w_row_sel = 2'd1; w_in_col_flat = {2'b00, 2'b10, 2'b00, 2'b00}; tick();
        w_row_sel = 2'd2; w_in_col_flat = {2'b10, 2'b00, 2'b00, 2'b00}; tick();
        w_row_sel = 2'd3; w_in_col_flat = {2'b10, 2'b00, 2'b00, 2'b00}; tick();
        load_w = 0;

        h_in_flat = {8'sd0, 8'sd0, 8'sd64, 8'sd64};
        repeat (10) tick();
        step_tok = 1; tick(); step_tok = 0;
        tok1 = tok_id_q; pos1 = pos_q; mask1 = causal_mask;

        h_in_flat = {8'sd64, 8'sd64, 8'sd0, 8'sd0};
        repeat (10) tick();
        step_tok = 1; tick(); step_tok = 0;

        if (tok1 !== 2'd2 || pos1 !== 4'd1 || mask1 !== 4'b0011 || tok_id_q !== 2'd3 || !halted_q) begin
            $display("FAIL: tok1=%0d pos1=%0d mask1=%b tok_eos=%0d halted=%0b", tok1, pos1, mask1, tok_id_q, halted_q);
            $fatal(1);
        end
        $display("PASS: tok1=%0d pos1=%0d mask1=%b tok_eos=%0d halted=%0b rng=%h",
            tok1, pos1, mask1, tok_id_q, halted_q, rng16_q);
        $finish;
    end
endmodule
