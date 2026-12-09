// Auto-generated self-checking testbench for SiCore-ClusterOpticTile (Verilator & Icarus Verilog)
module tb_sicore_cluster_optic_tile;
    logic              clk = 0, rst_n = 0, step_en = 0;
    logic signed [7:0] g0 = 0, g1 = 0, g2 = 0, g3 = 0;
    logic [1:0]        sh_sel = 2'd2;
    logic signed [7:0] loc0 = 8'sd50, loc1 = -8'sd40, loc2 = 8'sd120, loc3 = -8'sd120;
    logic [1:0]        q_rem0 = 2'b01, q_rem1 = 2'b11, q_rem2 = 2'b01, q_rem3 = 2'b11;
    logic              cred_init_load = 0, tx_send = 0, rx_credit_ret = 0;
    logic [1:0]        tx_vc = 2'd0, rx_vc = 2'd0;

    logic [1:0]        q_out0, q_out1, q_out2, q_out3;
    logic signed [7:0] deq0, deq1, deq2, deq3, err_q0, err_q1, err_q2, err_q3;
    logic signed [7:0] red0, red1, red2, red3;
    logic [3:0]        vc_can_send, vc0_cred_q;
    logic              backpressure_any;

    sicore_cluster_optic_tile dut (.*);

    task automatic tick;
        #5 clk = 1; #5 clk = 0;
    endtask

    int tot_in, tot_deq;
    initial begin
        rst_n = 0; tick(); rst_n = 1;

        // 1. 4-VC credit init -> 2 sends -> 1 return -> 7 credits
        cred_init_load = 1; tick(); cred_init_load = 0;
        tx_send = 1; tx_vc = 2'd0; tick(); tick(); tx_send = 0;
        rx_credit_ret = 1; rx_vc = 2'd0; tick(); rx_credit_ret = 0; #1;
        if (vc0_cred_q !== 4'd7 || backpressure_any) $fatal(1, "VC credit fail");

        // 2. EF21 conservation over 6 sub-threshold steps (g0 = +3 each -> sum 18 == 16 + err 2!)
        step_en = 1; g0 = 8'sd3; g1 = -8'sd5; g2 = 8'sd10; g3 = -8'sd2;
        tot_in = 0; tot_deq = 0;
        for (int k = 0; k < 6; k++) begin
            #1;
            tot_in  = tot_in + int'(g0);
            tot_deq = tot_deq + int'(deq0);
            tick();
        end
        #1;
        if (tot_in !== (tot_deq + int'(err_q0)))
            $fatal(1, "EF21 conservation fail: in=%0d deq=%0d err=%0d", tot_in, tot_deq, err_q0);

        // 3. Reduce-Scatter saturation check: 120 + 16 -> 127, -120 - 16 -> -128
        if (red0 !== 8'sd66 || red1 !== -8'sd56 || red2 !== 8'sd127 || red3 !== -8'sd128)
            $fatal(1, "RedScat4 fail: %0d %0d %0d %0d", red0, red1, red2, red3);

        $display("PASS: SiCore-ClusterOpticTile (EF21 Mass=%0d=%0d+%0d | RedScat4=%0d | VC0=%0d PASS)!", tot_in, tot_deq, err_q0, red2, vc0_cred_q);
        $finish;
    end
endmodule
