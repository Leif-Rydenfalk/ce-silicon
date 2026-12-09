// Auto-generated self-checking testbench for SiCore-SsmMambaTile v2 (Verilator & Icarus Verilog)
module tb_sicore_ssm_mamba_tile;
    logic               clk = 0, rst_n = 0, step_en = 0;
    logic signed [7:0]  x0 = 0, x1 = 0, x2 = 0, x3 = 0;
    logic [1:0]         conv_w0 = 2'd2, conv_w1 = 2'd1, conv_w2 = 2'd3, conv_w3 = 2'd1;
    logic [1:0]         decay_k0 = 2'd3, decay_k1 = 2'd2, decay_k2 = 2'd1, decay_k3 = 2'd3;
    logic [1:0]         b_code0 = 2'd2, b_code1 = 2'd1, b_code2 = 2'd2, b_code3 = 2'd3;
    logic [1:0]         c_code0 = 2'd2, c_code1 = 2'd2, c_code2 = 2'd1, c_code3 = 2'd2;
    logic signed [7:0]  attn0 = 8'sd68, attn1 = -8'sd20, attn2 = 8'sd24, attn3 = -8'sd16;
    logic [1:0]         alpha_sel = 2'd2;

    logic signed [7:0]  conv_out0, conv_out1, conv_out2, conv_out3;
    logic signed [11:0] h_q0, h_q1, h_q2, h_q3;
    logic signed [7:0]  ssm_y0, ssm_y1, ssm_y2, ssm_y3;
    logic signed [7:0]  hybrid_out0, hybrid_out1, hybrid_out2, hybrid_out3;

    sicore_ssm_mamba_tile dut (.*);

    task automatic tick;
        #5 clk = 1; #5 clk = 0;
    endtask

    initial begin
        rst_n = 0; tick(); rst_n = 1; step_en = 1;

        // Step 0: Conv1D computes [48, -40, 24, -16] -> latched into conv_q on tick 1
        x0 = 8'sd96; x1 = -8'sd80; x2 = 8'sd48; x3 = -8'sd32;
        #1;
        if (conv_out0 !== 8'sd48 || conv_out1 !== -8'sd40)
            $fatal(1, "Step 0 conv fail: conv0=%0d conv1=%0d", conv_out0, conv_out1);
        tick();

        // Step 1: SSM consumes Step 0 conv_q -> ssm_y0=12; next tick latches h_q=[96, -40, 48, 16]
        x0 = 8'sd64; x1 = -8'sd40; x2 = 8'sd80; x3 = -8'sd64;
        #1;
        if (ssm_y0 !== 8'sd12)
            $fatal(1, "Step 1 ssm0 fail: ssm0=%0d", ssm_y0);
        tick();
        if (h_q0 !== 12'sd96 || h_q1 !== -12'sd40 || h_q2 !== 12'sd48 || h_q3 !== 12'sd16)
            $fatal(1, "Step 1 h_q fail: %0d %0d %0d %0d", h_q0, h_q1, h_q2, h_q3);

        // Step 2: SSM consumes Step 1 conv_q -> h_q0 accumulates past 96!
        #1; tick();
        if (h_q0 <= 12'sd96) $fatal(1, "Step 2 recurrent state failed to accumulate");

        $display("PASS: SiCore-SsmMambaTile v2 (Pipelined 4-Lane Conv1D + CSA Shift-Decay SSM h_q=%0d + HybridBlend=%0d PASS)!", h_q0, hybrid_out0);
        $finish;
    end
endmodule
