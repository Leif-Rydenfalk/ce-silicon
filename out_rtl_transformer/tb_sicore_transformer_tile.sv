// End-to-End Self-Checking Testbench for SiCore-TransformerTile (Verilator & Icarus Verilog)
`timescale 1ns/1ps

module tb_sicore_transformer_tile;
    logic               clk = 1'b0, rst_n = 1'b0;
    logic signed [7:0]  x_in_0, x_in_1, x_in_2, x_in_3;
    logic signed [7:0]  attn_s0, attn_s1, attn_s2, attn_s3;
    logic        [3:0]  causal_mask;
    logic        [127:0] v_in_flat;
    logic               load_w = 1'b0, w2_mode = 1'b1, override_dense = 1'b0, do_relu = 1'b1;
    logic        [1:0]  w_row_sel = 2'd0;
    logic signed [7:0]  moe_s0, moe_s1, moe_s2, moe_s3;
    logic        [1:0]  w_c0, w_c1, w_c2, w_c3;
    logic        [9:0]  p_sum_q;
    logic        [3:0]  expert_mask_q;
    logic signed [7:0]  h_attn_0, h_attn_1, h_attn_2, h_attn_3;
    logic signed [7:0]  y_out_0, y_out_1, y_out_2, y_out_3;

    sicore_transformer_tile dut (.*);

    task automatic tick();
        clk = 1'b0; #5; clk = 1'b1; #5; clk = 1'b0; #1;
    endtask

    initial begin
        x_in_0 = 8'sd5; x_in_1 = 8'sd10; x_in_2 = -8'sd4; x_in_3 = 8'sd8;
        attn_s0 = 8'sd20; attn_s1 = 8'sd20; attn_s2 = 8'sd127; attn_s3 = 8'sd127;
        causal_mask = 4'b0011;
        v_in_flat = 128'd0;
        v_in_flat[  7:  0] = 8'sd10;  v_in_flat[ 15:  8] = 8'sd20;  v_in_flat[ 23: 16] = 8'sd99; v_in_flat[ 31: 24] = 8'sd99;
        v_in_flat[ 39: 32] = 8'sd4;   v_in_flat[ 47: 40] = 8'sd16;  v_in_flat[ 55: 48] = 8'sd99; v_in_flat[ 63: 56] = 8'sd99;
        v_in_flat[ 71: 64] = -8'sd12; v_in_flat[ 79: 72] = 8'sd4;   v_in_flat[ 87: 80] = 8'sd99; v_in_flat[ 95: 88] = 8'sd99;
        v_in_flat[103: 96] = 8'sd20;  v_in_flat[111:104] = 8'sd4;   v_in_flat[119:112] = 8'sd99; v_in_flat[127:120] = 8'sd99;
        moe_s0 = -8'sd10; moe_s1 = 8'sd80; moe_s2 = 8'sd5; moe_s3 = 8'sd95;
        w_c0 = 2'b00; w_c1 = 2'b00; w_c2 = 2'b00; w_c3 = 2'b00;

        rst_n = 1'b0; tick(); rst_n = 1'b1;

        // Load W2A8 weights: row 0 = +1, row 1 = +2, row 2 = +1, row 3 = 0
        load_w = 1'b1;
        w_row_sel = 2'd0; w_c0 = 2'b01; w_c1 = 2'b01; w_c2 = 2'b01; w_c3 = 2'b01; tick();
        w_row_sel = 2'd1; w_c0 = 2'b10; w_c1 = 2'b10; w_c2 = 2'b10; w_c3 = 2'b10; tick();
        w_row_sel = 2'd2; w_c0 = 2'b01; w_c1 = 2'b01; w_c2 = 2'b01; w_c3 = 2'b01; tick();
        w_row_sel = 2'd3; w_c0 = 2'b00; w_c1 = 2'b00; w_c2 = 2'b00; w_c3 = 2'b00; tick();
        load_w = 1'b0;

        for (int cyc = 0; cyc < 10; cyc++) tick();

        if (p_sum_q !== 10'd256 || expert_mask_q !== 4'b1010)
            $fatal(1, "FAIL ctrl: p_sum=%0d mask=%b", p_sum_q, expert_mask_q);
        if (h_attn_0 !== 8'sd20 || h_attn_1 !== 8'sd20 || h_attn_2 !== -8'sd8 || h_attn_3 !== 8'sd20)
            $fatal(1, "FAIL h_attn: (%0d,%0d,%0d,%0d)", h_attn_0, h_attn_1, h_attn_2, h_attn_3);
        if (y_out_0 !== 8'sd20 || y_out_1 !== 8'sd26 || y_out_2 !== -8'sd8 || y_out_3 !== 8'sd26)
            $fatal(1, "FAIL y_out: (%0d,%0d,%0d,%0d)", y_out_0, y_out_1, y_out_2, y_out_3);

        $display("PASS tb_sicore_transformer_tile: p_sum=%0d mask=%b h_attn=(%0d,%0d,%0d,%0d) y_out=(%0d,%0d,%0d,%0d)",
                 p_sum_q, expert_mask_q, h_attn_0, h_attn_1, h_attn_2, h_attn_3, y_out_0, y_out_1, y_out_2, y_out_3);
        $finish;
    end
endmodule
