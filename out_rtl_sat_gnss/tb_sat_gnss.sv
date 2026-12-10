// Self-checking testbench for SiCore-SatGnssTile
module tb_sat_gnss;
    logic               clk, rst_n, en, vit_init_en, lock_det_q, carrier_lock_q, data_bit_q;
    logic signed  [7:0] rx0, rx1, rx2, rx3, rx4, rx5, rx6, rx7, iv, qv;
    logic         [7:0] prn_p, prn_e, prn_l, lock_thr, pm0_q, pm1_q, pm2_q, pm3_q;
    logic         [3:0] vit_rx0, vit_rx1, surv_q;
    logic signed [10:0] corr_p_q;
    logic signed  [8:0] dll_err_q, phase_err_q;
    logic signed  [9:0] freq_q;
    logic        [11:0] phase_q;
    logic         [1:0] best_state_q;

    sicore_sat_gnss_tile dut (.*);
    initial clk = 1'b0;
    always #5 clk = ~clk;

    initial begin
        rst_n = 0; en = 0; vit_init_en = 1;
        // PRN = 8'b1011_0010 -> matching BPSK RX (±20)
        prn_p = 8'b1011_0010; prn_e = 8'b0110_0101; prn_l = 8'b0101_1001; lock_thr = 8'd100;
        rx0 = 8'sd20;  rx1 = -8'sd20; rx2 = 8'sd20;  rx3 = 8'sd20;
        rx4 = -8'sd20; rx5 = -8'sd20; rx6 = 8'sd20;  rx7 = -8'sd20;
        iv = -8'sd60; qv = -8'sd16;
        vit_rx0 = 4'd14; vit_rx1 = 4'd15;
        @(posedge clk); #1; rst_n = 1; en = 1;
        @(posedge clk); #1;
        if (corr_p_q !== 11'sd160 || dll_err_q !== 9'sd0 || lock_det_q !== 1'b1 ||
            phase_err_q !== 9'sd16 || freq_q !== 10'sd2 || phase_q !== 12'd10 ||
            carrier_lock_q !== 1'b1 || data_bit_q !== 1'b0) begin
            $display("FAIL C1: cp=%0d dll=%0d lk=%b pe=%0d fq=%0d ph=%0d cl=%b db=%b",
                     corr_p_q, dll_err_q, lock_det_q, phase_err_q, freq_q, phase_q, carrier_lock_q, data_bit_q);
            $fatal(1);
        end
        vit_init_en = 0;
        @(posedge clk); #1;
        if (pm0_q !== 8'd29 || pm1_q !== 8'd78 || pm2_q !== 8'd1 || pm3_q !== 8'd78 ||
            surv_q !== 4'b0010 || best_state_q !== 2'd2) begin
            $display("FAIL C2: pm=%0d,%0d,%0d,%0d surv=%b best=%0d",
                     pm0_q, pm1_q, pm2_q, pm3_q, surv_q, best_state_q);
            $fatal(1);
        end
        $display("PASS: SiCore-SatGnssTile (PRN=+160 Lock + Costas PLL + Viterbi ACS4 State2@1 PASS)!");
        $finish;
    end
endmodule
