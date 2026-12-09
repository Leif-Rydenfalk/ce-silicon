// Auto-generated self-checking testbench for SiCore-RoboticsVlaTile (Verilator & Icarus Verilog)
module tb_sicore_robotics_vla_tile;
    logic              clk = 0, rst_n = 0, init_load = 0, step_en = 0, estop_n = 1;
    logic [1:0]        dt_sh = 2'd1, kp_sh = 2'd1, kd_sh = 2'd1;
    logic signed [7:0] a_init0 = 8'sd20, a_init1 = -8'sd30, a_init2 = 8'sd50, a_init3 = -8'sd60;
    logic signed [7:0] v0 = 8'sd40, v1 = -8'sd20, v2 = 8'sd60, v3 = -8'sd80;
    logic signed [7:0] meas0 = 0, meas1 = 0, meas2 = 0, meas3 = 0;
    logic [6:0]        max_torque = 7'd50;

    logic signed [7:0] a0_q, a1_q, a2_q, a3_q, u0_q, u1_q, u2_q, u3_q, tau0, tau1, tau2, tau3;
    logic [3:0]        intervened_mask;
    logic              any_intervened;

    sicore_robotics_vla_tile dut (.*);

    task automatic tick;
        #5 clk = 1; #5 clk = 0;
    endtask

    initial begin
        rst_n = 0; tick(); rst_n = 1;
        init_load = 1; tick(); init_load = 0;
        step_en = 1; tick(); #1;
        if (a0_q !== 8'sd40 || a1_q !== -8'sd40 || a2_q !== 8'sd80 || a3_q !== -8'sd100)
            $fatal(1, "FlowDenoise4 fail: [%0d,%0d,%0d,%0d]", a0_q, a1_q, a2_q, a3_q);
        if (tau0 !== 8'sd40 || tau1 !== -8'sd50 || tau2 !== 8'sd50 || tau3 !== -8'sd50 || intervened_mask !== 4'b1110)
            $fatal(1, "SafetyGuard4 fail: [%0d,%0d,%0d,%0d] mask=%b", tau0, tau1, tau2, tau3, intervened_mask);

        estop_n = 0; #1;
        if (tau0 !== 8'sd0 || tau1 !== 8'sd0 || tau2 !== 8'sd0 || tau3 !== 8'sd0 || !any_intervened)
            $fatal(1, "Hardware E-Stop fail!");

        $display("PASS: SiCore-RoboticsVlaTile (FlowPose=[%0d,%0d,%0d,%0d] | SafeTau=[40,-50,50,-50] | EStop=0 PASS)!",
                 a0_q, a1_q, a2_q, a3_q);
        $finish;
    end
endmodule
