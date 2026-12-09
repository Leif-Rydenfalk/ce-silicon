// Self-checking testbench for SiCore-AttnCore (Verilator & Icarus Verilog)
`timescale 1ns/1ps

module tb_sicore_attn_core;
    logic               clk = 1'b0;
    logic               rst_n = 1'b0;
    logic signed [7:0]  score_0, score_1, score_2, score_3;
    logic        [3:0]  causal_mask;
    logic        [127:0] v_in_flat;
    logic               kv_we = 1'b0;
    logic        [1:0]  kv_waddr = 2'd0;
    logic        [7:0]  kv_wdata = 8'd0;
    logic        [1:0]  kv_raddr_a = 2'd0;
    logic        [1:0]  kv_raddr_b = 2'd0;
    logic signed [7:0]  s_max_q;
    logic        [7:0]  p_weight_0, p_weight_1, p_weight_2, p_weight_3;
    logic        [9:0]  p_sum_q;
    logic signed [17:0] pv_out_0, pv_out_1, pv_out_2, pv_out_3;
    logic        [7:0]  kv_rdata_a, kv_rdata_b;

    sicore_attn_core dut (.*);

    task automatic tick();
        clk = 1'b0; #5;
        clk = 1'b1; #5;
        clk = 1'b0; #1;
    endtask

    initial begin
        score_0 = 8'sd0; score_1 = 8'sd0; score_2 = 8'sd0; score_3 = 8'sd0;
        causal_mask = 4'b0000;
        v_in_flat = 128'd0;

        rst_n = 1'b0;
        tick();
        rst_n = 1'b1;

        // Write KV-SRAM entries
        kv_we = 1'b1;
        kv_waddr = 2'd1; kv_wdata = 8'hA5; tick();
        kv_waddr = 2'd3; kv_wdata = 8'h91; tick();
        kv_we = 1'b0;
        kv_raddr_a = 2'd1; kv_raddr_b = 2'd3; #1;
        if (kv_rdata_a !== 8'hA5 || kv_rdata_b !== 8'h91)
            $fatal(1, "FAIL KV-SRAM: %h %h", kv_rdata_a, kv_rdata_b);

        // Causal-masked FlashAttention test: scores=(12, 20, 127, 120), mask=4'b0011
        // s_max = 20 -> d0=8 (p0=32), d1=0 (p1=128), d2,d3 masked (p2=0, p3=0) -> p_sum = 160!
        score_0 = 8'sd12; score_1 = 8'sd20; score_2 = 8'sd127; score_3 = 8'sd120;
        causal_mask = 4'b0011;
        v_in_flat[  7:  0] = 8'sd10;  v_in_flat[ 15:  8] = 8'sd20;   v_in_flat[ 23: 16] = 8'sd100; v_in_flat[ 31: 24] = -8'sd100;
        v_in_flat[ 39: 32] = -8'sd5;  v_in_flat[ 47: 40] = 8'sd15;   v_in_flat[ 55: 48] = 8'sd99;  v_in_flat[ 63: 56] = 8'sd88;
        v_in_flat[ 71: 64] = 8'sd64;  v_in_flat[ 79: 72] = -8'sd32;  v_in_flat[ 87: 80] = 8'sd50;  v_in_flat[ 95: 88] = -8'sd50;
        v_in_flat[103: 96] = 8'sd127; v_in_flat[111:104] = -8'sd128; v_in_flat[119:112] = 8'sd77;  v_in_flat[127:120] = -8'sd77;
        tick();

        if (s_max_q !== 8'sd20 || p_sum_q !== 10'd160 || p_weight_0 !== 8'd32 || p_weight_1 !== 8'd128)
            $fatal(1, "FAIL Softmax: smax=%0d psum=%0d p=(%0d,%0d,%0d,%0d)",
                   s_max_q, p_sum_q, p_weight_0, p_weight_1, p_weight_2, p_weight_3);
        if (pv_out_0 !== 18'sd2880 || pv_out_1 !== 18'sd1760 || pv_out_2 !== -18'sd2048 || pv_out_3 !== -18'sd12320)
            $fatal(1, "FAIL PV: (%0d,%0d,%0d,%0d)", pv_out_0, pv_out_1, pv_out_2, pv_out_3);

        $display("PASS tb_sicore_attn_core: smax=%0d p_sum=%0d pv=(%0d,%0d,%0d,%0d) kv=(%h,%h)",
                 s_max_q, p_sum_q, pv_out_0, pv_out_1, pv_out_2, pv_out_3, kv_rdata_a, kv_rdata_b);
        $finish;
    end
endmodule
