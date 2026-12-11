// Self-checking testbench for SiCore-EvMotorFocTile
module tb_ev_motor_foc;
    logic              clear_fault, clk, rst_n, en, reset_int, deadtime_blank, desat_trip_n, fault_trip_q;
    logic signed [7:0] ia, ib, id_ref, iq_ref, i_alpha_q, i_beta_q, id_q, iq_q, vd_q, vq_q;
    logic        [2:0] oct, gate_hi_q, gate_lo_q;
    logic        [7:0] pwm_cnt, i_max, duty_a_q, duty_b_q, duty_c_q;

    sicore_ev_motor_foc_tile dut (.*);
    initial clk = 1'b0;
    always #5 clk = ~clk;

    initial begin
        rst_n = 0; en = 0; reset_int = 1; clear_fault = 0;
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
        // C3 (changed from the original, which was wrong here): the PI voltages (vd,vq)=(-70,63) are in the
        // rotating d/q frame and now go through the inverse Park transform (oct=1) before SVPWM, so the expected
        // duties are 53,191,203 (python reference foc_model.py), not the 49,207,101 that fed d/q straight into SVPWM.
        if (duty_a_q !== 8'd53 || duty_b_q !== 8'd191 || duty_c_q !== 8'd203 || fault_trip_q !== 1'b0) begin
            $display("FAIL C3: d=%0d,%0d,%0d tr=%b", duty_a_q, duty_b_q, duty_c_q, fault_trip_q);
            $fatal(1);
        end
        repeat (4) @(posedge clk);
        #1;
        // after the dead time has elapsed: a low (53<128) -> lo on; b,c high (191,203>128) -> hi on
        if (gate_hi_q !== 3'b110 || gate_lo_q !== 3'b001) begin
            $display("FAIL C3b: hi=%b lo=%b", gate_hi_q, gate_lo_q); $fatal(1);
        end
        ia = 8'sd60; ib = 8'sd50; // |ic| = 110 > i_max=90 -> ISO-26262 TRIP!
        @(posedge clk); #1;
        if (fault_trip_q !== 1'b1 || gate_hi_q !== 3'b000 || gate_lo_q !== 3'b000) begin
            $display("FAIL C4: tr=%b hi=%b lo=%b", fault_trip_q, gate_hi_q, gate_lo_q); $fatal(1);
        end
        ia = 8'sd0; ib = 8'sd0; // fault source gone: fault must stay latched, gates must stay off
        repeat (3) @(posedge clk); #1;
        if (fault_trip_q !== 1'b1 || gate_hi_q !== 3'b000 || gate_lo_q !== 3'b000) begin
            $display("FAIL C5: latch tr=%b hi=%b lo=%b", fault_trip_q, gate_hi_q, gate_lo_q); $fatal(1);
        end
        clear_fault = 1; @(posedge clk); #1; // clear while still enabled: refused
        if (fault_trip_q !== 1'b1) begin $display("FAIL C6: cleared while enabled"); $fatal(1); end
        en = 0; @(posedge clk); #1; // clear while disabled and fault gone: accepted
        if (fault_trip_q !== 1'b0) begin $display("FAIL C7: not cleared"); $fatal(1); end
        $display("PASS: SiCore-EvMotorFocTile (Clarke/Park + PI + InvPark + SVPWM[53,191,203] + overcurrent trip + latch + clear) -- simulation only");
        $finish;
    end
endmodule
