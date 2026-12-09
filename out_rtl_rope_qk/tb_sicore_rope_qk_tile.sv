`timescale 1ns/1ps
module tb_sicore_rope_qk_tile;
    logic clk = 0, rst_n = 0, k_we = 0;
    logic [1:0]   k_waddr = 0;
    logic [4:0]   pos_q_lo = 0, pos_q_hi = 0, pos_k_lo = 0, pos_k_hi = 0;
    logic [31:0]  q_in_flat = 0, k_in_flat = 0, x_in_flat = 0;
    logic [3:0]   causal_mask = 0;
    logic [127:0] v_in_flat = 0;
    logic [31:0]  rq_flat, score_flat, attn_norm_flat, h_attn_flat;
    logic [9:0]   p_sum_q;

    sicore_rope_qk_tile dut (.*);
    always #5 clk = ~clk;

    task automatic tick();
        @(posedge clk);
        #1;
    endtask

    initial begin
        rst_n = 0; tick();
        rst_n = 1;

        // Stream 4 raw Keys through on-chip CORDIC RoPE into K-Cache
        k_we = 1;
        k_in_flat = {8'sd0, 8'sd64, 8'sd0, 8'sd64};
        pos_k_lo = 5'b00100; pos_k_hi = 5'b00100; k_waddr = 2'd0; tick();
        pos_k_lo = 5'b00100; pos_k_hi = 5'b00100; k_waddr = 2'd1; tick();
        pos_k_lo = 5'b10100; pos_k_hi = 5'b10100; k_waddr = 2'd2; tick(); // 180 deg rotated!
        pos_k_lo = 5'b00100; pos_k_hi = 5'b00100; k_waddr = 2'd3; tick();
        k_we = 0;

        // Drive raw Query + Residual x_in + V
        q_in_flat = {8'sd0, 8'sd64, 8'sd0, 8'sd64};
        pos_q_lo = 5'b00100; pos_q_hi = 5'b00100;
        x_in_flat = {8'sd8, -8'sd4, 8'sd10, 8'sd5};
        causal_mask = 4'b0111;
        // v_in[d][k]
        v_in_flat[ 0*8 +: 8] =  8'sd10; v_in_flat[ 1*8 +: 8] =  8'sd20; v_in_flat[ 2*8 +: 8] = -8'sd99; v_in_flat[ 3*8 +: 8] = 8'sd99;
        v_in_flat[ 4*8 +: 8] =   8'sd4; v_in_flat[ 5*8 +: 8] =  8'sd16; v_in_flat[ 6*8 +: 8] = -8'sd99; v_in_flat[ 7*8 +: 8] = 8'sd99;
        v_in_flat[ 8*8 +: 8] = -8'sd12; v_in_flat[ 9*8 +: 8] =   8'sd4; v_in_flat[10*8 +: 8] = -8'sd99; v_in_flat[11*8 +: 8] = 8'sd99;
        v_in_flat[12*8 +: 8] =  8'sd20; v_in_flat[13*8 +: 8] =   8'sd4; v_in_flat[14*8 +: 8] = -8'sd99; v_in_flat[15*8 +: 8] = 8'sd99;

        repeat (6) tick();

        if (p_sum_q !== 10'd256 ||
            $signed(h_attn_flat[7:0])   !== 8'sd20 ||
            $signed(h_attn_flat[15:8])  !== 8'sd20 ||
            $signed(h_attn_flat[23:16]) !== -8'sd8 ||
            $signed(h_attn_flat[31:24]) !== 8'sd20) begin
            $display("FAIL: p_sum=%0d scores=(%0d,%0d,%0d,%0d) h_attn=(%0d,%0d,%0d,%0d)",
                p_sum_q,
                $signed(score_flat[7:0]), $signed(score_flat[15:8]),
                $signed(score_flat[23:16]), $signed(score_flat[31:24]),
                $signed(h_attn_flat[7:0]), $signed(h_attn_flat[15:8]),
                $signed(h_attn_flat[23:16]), $signed(h_attn_flat[31:24]));
            $fatal(1);
        end
        $display("PASS: p_sum=%0d scores=(%0d,%0d,%0d,%0d) norm=(%0d,%0d,%0d,%0d) h_attn=(%0d,%0d,%0d,%0d)",
            p_sum_q,
            $signed(score_flat[7:0]), $signed(score_flat[15:8]),
            $signed(score_flat[23:16]), $signed(score_flat[31:24]),
            $signed(attn_norm_flat[7:0]), $signed(attn_norm_flat[15:8]),
            $signed(attn_norm_flat[23:16]), $signed(attn_norm_flat[31:24]),
            $signed(h_attn_flat[7:0]), $signed(h_attn_flat[15:8]),
            $signed(h_attn_flat[23:16]), $signed(h_attn_flat[31:24]));
        $finish;
    end
endmodule
