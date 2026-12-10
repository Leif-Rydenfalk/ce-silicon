// Top-level SiCore-SatGnssTile (PRN Gold-Code Correlator8 + Costas PLL + 4-State Viterbi ACS)
module sicore_sat_gnss_tile (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               en,
    input  logic signed  [7:0] rx0, rx1, rx2, rx3, rx4, rx5, rx6, rx7,
    input  logic         [7:0] prn_p, prn_e, prn_l, lock_thr,
    input  logic signed  [7:0] iv, qv,
    input  logic               vit_init_en,
    input  logic         [3:0] vit_rx0, vit_rx1,
    output logic signed [10:0] corr_p_q,
    output logic signed  [8:0] dll_err_q,
    output logic               lock_det_q,
    output logic signed  [8:0] phase_err_q,
    output logic signed  [9:0] freq_q,
    output logic        [11:0] phase_q,
    output logic               carrier_lock_q,
    output logic               data_bit_q,
    output logic         [7:0] pm0_q, pm1_q, pm2_q, pm3_q,
    output logic         [3:0] surv_q,
    output logic         [1:0] best_state_q
);
    prn_correlator8 u_prn (
        .clk(clk), .rst_n(rst_n), .en(en),
        .rx0(rx0), .rx1(rx1), .rx2(rx2), .rx3(rx3), .rx4(rx4), .rx5(rx5), .rx6(rx6), .rx7(rx7),
        .prn_p(prn_p), .prn_e(prn_e), .prn_l(prn_l), .lock_thr(lock_thr),
        .corr_p_q(corr_p_q), .dll_err_q(dll_err_q), .lock_det_q(lock_det_q)
    );
    costas_discrim8 u_cos (
        .clk(clk), .rst_n(rst_n), .en(en),
        .i_val(iv), .q_val(qv),
        .phase_err_q(phase_err_q), .freq_q(freq_q), .phase_q(phase_q),
        .carrier_lock_q(carrier_lock_q), .data_bit_q(data_bit_q)
    );
    viterbi_acs4 u_vit (
        .clk(clk), .rst_n(rst_n), .en(en), .init_en(vit_init_en),
        .rx0(vit_rx0), .rx1(vit_rx1),
        .pm0_q(pm0_q), .pm1_q(pm1_q), .pm2_q(pm2_q), .pm3_q(pm3_q),
        .surv_q(surv_q), .best_state_q(best_state_q)
    );
endmodule
