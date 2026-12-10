// Self-checking testbench for SiCore-EvMotorFocTile
module tb_ev_motor_foc;
    logic              clk, rst_n, en, reset_int, deadtime_blank, desat_trip_n, fault_trip_q;
    logic signed [7:0] ia, ib, id_ref, iq_ref, i_alpha_q, i_beta_q, id_q, iq_q, vd_q, vq_q;
    logic        [2:0] oct, gate_hi_q, gate_lo_q;
    logic        [7:0] pwm_cnt, i_max, duty_a_q, duty_b_q, duty_c_q;

    sicore_ev_motor_foc_tile dut (.*);
    initial clk = 1'b0;
    always #5 clk = ~clk;

    initial begin
        rst_n = 0; en = 0; reset_int = 1;
        ia = 8'sd40; ib = 8'sd20; oct = 3'd1;
        id_ref = 8'sd0; iq_ref = 8'sd60;
        pwm_cnt = 8'd128; i_max = 8'd90;
        deadtime_blank = 1'b0; desat_trip_n = 1'b1;
        @(posedge clk); #1; rst_n = 1; en = 1;
        @(posedge clk); #1;
        if (i_alpha_q !== 8'sd40 || i_beta_q !== 8'sd46 || id_q !== 8'sd62 || iq_q !== 8'sd4) begin
            $display("FAIL C1: ia=%0d ib=%0d id=%0d iq=%0d", i_alpha_q, i_beta_q, id_q, iq_q); $fatal(1);
        end
        reset_int = 0;
        @(posedge clk); #1;
        if (vd_q !== -8'sd70 || vq_q !== 8'sd63) begin
            $display("FAIL C2: vd=%0d vq=%0d", vd_q, vq_q); $fatal(1);
        end
        @(posedge clk); #1;
        if (duty_a_q !== 8'd49 || duty_b_q !== 8'd207 || duty_c_q !== 8'd101 ||
            gate_hi_q !== 3'b010 || gate_lo_q !== 3'b101 || fault_trip_q !== 1'b0) begin
            $display("FAIL C3: d=%0d,%0d,%0d hi=%b lo=%b tr=%b",
                     duty_a_q, duty_b_q, duty_c_q, gate_hi_q, gate_lo_q, fault_trip_q);
            $fatal(1);
        end
        ia = 8'sd60; ib = 8'sd50; // |ic| = 110 > i_max=90 -> ISO-26262 TRIP!
        @(posedge clk); #1;
        if (fault_trip_q !== 1'b1 || gate_hi_q !== 3'b000 || gate_lo_q !== 3'b000) begin
            $display("FAIL C4: tr=%b hi=%b lo=%b", fault_trip_q, gate_hi_q, gate_lo_q); $fatal(1);
        end
        $display("PASS: SiCore-EvMotorFocTile (Clarke/Park + PI + SVPWM[49,207,101] + ISO-26262 Overcurrent Trip PASS)!");
        $finish;
    end
endmodule
