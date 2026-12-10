// Top-level SiCore-EvMotorFocTile (Clarke/Park + Dual-Axis PI + SVPWM + ISO-26262 Safety Bridge)
module sicore_ev_motor_foc_tile (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              en,
    input  logic signed [7:0] ia, ib,
    input  logic        [2:0] oct,
    input  logic signed [7:0] id_ref, iq_ref,
    input  logic              reset_int,
    input  logic        [7:0] pwm_cnt, i_max,
    input  logic              deadtime_blank, desat_trip_n,
    output logic signed [7:0] i_alpha_q, i_beta_q, id_q, iq_q,
    output logic signed [7:0] vd_q, vq_q,
    output logic        [7:0] duty_a_q, duty_b_q, duty_c_q,
    output logic        [2:0] gate_hi_q, gate_lo_q,
    output logic              fault_trip_q
);
    /* verilator lint_off UNUSEDSIGNAL */
    logic signed [7:0] int_d_q, int_q_q;
    /* verilator lint_on UNUSEDSIGNAL */

    clarke_park_zeromul u_cp (
        .clk(clk), .rst_n(rst_n), .en(en),
        .ia(ia), .ib(ib), .oct(oct),
        .i_alpha_q(i_alpha_q), .i_beta_q(i_beta_q), .id_q(id_q), .iq_q(iq_q)
    );
    foc_pi_ctrl2 u_pi (
        .clk(clk), .rst_n(rst_n), .en(en),
        .id_in(id_q), .iq_in(iq_q), .id_ref(id_ref), .iq_ref(iq_ref), .reset_int(reset_int),
        .vd_q(vd_q), .vq_q(vq_q), .int_d_q(int_d_q), .int_q_q(int_q_q)
    );
    svpwm_safety_bridge u_sv (
        .clk(clk), .rst_n(rst_n), .en(en),
        .v_alpha(vd_q), .v_beta(vq_q), .pwm_cnt(pwm_cnt),
        .ia(ia), .ib(ib), .i_max(i_max),
        .deadtime_blank(deadtime_blank), .desat_trip_n(desat_trip_n),
        .duty_a_q(duty_a_q), .duty_b_q(duty_b_q), .duty_c_q(duty_c_q),
        .gate_hi_q(gate_hi_q), .gate_lo_q(gate_lo_q), .fault_trip_q(fault_trip_q)
    );
endmodule
