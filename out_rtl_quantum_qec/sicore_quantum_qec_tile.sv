// Top-level Dual-Logical-Qubit SiCore-QuantumQecTile ([[9,1,3]] Surface Code + Lattice Surgery ZZ)
module sicore_quantum_qec_tile (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [8:0] q0_data_x, q0_data_z,
    input  logic [3:0] q0_sz_r1, q0_sz_r2, q0_sx_r1, q0_sx_r2,
    input  logic       q0_t_meas,
    input  logic [8:0] q1_data_x, q1_data_z,
    input  logic [3:0] q1_sz_r1, q1_sz_r2, q1_sx_r1, q1_sx_r2,
    input  logic       q1_t_meas,
    output logic [3:0] q0_syn_z_q, q0_syn_x_q,
    output logic [8:0] q0_corr_x_q, q0_corr_z_q,
    output logic       q0_log_z_q, q0_s_ff_q,
    output logic [8:0] q1_corr_x_q, q1_corr_z_q,
    output logic       q1_merge_zz_q
);
    /* verilator lint_off UNUSEDSIGNAL */
    logic [3:0] q0_dz, q0_dx, q1_sz, q1_sx, q1_dz, q1_dx;
    logic       q0_dbl, q1_dbl, q0_lx, q0_mzz, q1_lz, q1_lx, q1_sff;
    logic [8:0] q0_fx, q0_fz, q1_fx, q1_fz;
    logic [7:0] q0_rnd, q0_evt, q1_rnd, q1_evt;
    /* verilator lint_on UNUSEDSIGNAL */

    surface_stabilizer9 u_q0_stab (
        .clk(clk), .rst_n(rst_n), .en(en),
        .data_x(q0_data_x), .data_z(q0_data_z),
        .meas_err_z(4'd0), .meas_err_x(4'd0),
        .syn_z_q(q0_syn_z_q), .syn_x_q(q0_syn_x_q),
        .defect_z_q(q0_dz), .defect_x_q(q0_dx)
    );
    mwpm_surface_dec9 u_q0_dec (
        .clk(clk), .rst_n(rst_n), .en(en),
        .syn_z_r0(q0_syn_z_q), .syn_z_r1(q0_sz_r1), .syn_z_r2(q0_sz_r2),
        .syn_x_r0(q0_syn_x_q), .syn_x_r1(q0_sx_r1), .syn_x_r2(q0_sx_r2),
        .corr_x_q(q0_corr_x_q), .corr_z_q(q0_corr_z_q), .double_err_q(q0_dbl)
    );
    pauli_frame_track9 u_q0_pf (
        .clk(clk), .rst_n(rst_n), .en(en),
        .corr_x(q0_corr_x_q), .corr_z(q0_corr_z_q),
        .t_meas_bit(q0_t_meas), .peer_log_z(1'b0),
        .frame_x_q(q0_fx), .frame_z_q(q0_fz),
        .log_z_flip_q(q0_log_z_q), .log_x_flip_q(q0_lx),
        .s_gate_ff_q(q0_s_ff_q), .merge_zz_q(q0_mzz),
        .rounds_cnt_q(q0_rnd), .corr_events_q(q0_evt)
    );

    surface_stabilizer9 u_q1_stab (
        .clk(clk), .rst_n(rst_n), .en(en),
        .data_x(q1_data_x), .data_z(q1_data_z),
        .meas_err_z(4'd0), .meas_err_x(4'd0),
        .syn_z_q(q1_sz), .syn_x_q(q1_sx),
        .defect_z_q(q1_dz), .defect_x_q(q1_dx)
    );
    mwpm_surface_dec9 u_q1_dec (
        .clk(clk), .rst_n(rst_n), .en(en),
        .syn_z_r0(q1_sz), .syn_z_r1(q1_sz_r1), .syn_z_r2(q1_sz_r2),
        .syn_x_r0(q1_sx), .syn_x_r1(q1_sx_r1), .syn_x_r2(q1_sx_r2),
        .corr_x_q(q1_corr_x_q), .corr_z_q(q1_corr_z_q), .double_err_q(q1_dbl)
    );
    pauli_frame_track9 u_q1_pf (
        .clk(clk), .rst_n(rst_n), .en(en),
        .corr_x(q1_corr_x_q), .corr_z(q1_corr_z_q),
        .t_meas_bit(q1_t_meas), .peer_log_z(q0_log_z_q),
        .frame_x_q(q1_fx), .frame_z_q(q1_fz),
        .log_z_flip_q(q1_lz), .log_x_flip_q(q1_lx),
        .s_gate_ff_q(q1_sff), .merge_zz_q(q1_merge_zz_q),
        .rounds_cnt_q(q1_rnd), .corr_events_q(q1_evt)
    );
endmodule
