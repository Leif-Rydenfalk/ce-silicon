// Pure-RTL Zero-Latency Hardware Pauli-Frame Register + T-Gate Feedforward + Lattice Surgery ZZ
module pauli_frame_track9 (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [8:0] corr_x,
    input  logic [8:0] corr_z,
    input  logic       t_meas_bit,
    input  logic       peer_log_z,
    output logic [8:0] frame_x_q,
    output logic [8:0] frame_z_q,
    output logic       log_z_flip_q,
    output logic       log_x_flip_q,
    output logic       s_gate_ff_q,
    output logic       merge_zz_q,
    output logic [7:0] rounds_cnt_q,
    output logic [7:0] corr_events_q
);
    logic [8:0] fx_n, fz_n;
    logic       lz_n, lx_n, had_c;

    always_comb begin
        fx_n  = frame_x_q ^ corr_x;
        fz_n  = frame_z_q ^ corr_z;
        lz_n  = fx_n[0] ^ fx_n[3] ^ fx_n[6];
        lx_n  = fz_n[0] ^ fz_n[1] ^ fz_n[2];
        had_c = (|corr_x) | (|corr_z);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            frame_x_q     <= 9'd0;
            frame_z_q     <= 9'd0;
            log_z_flip_q  <= 1'b0;
            log_x_flip_q  <= 1'b0;
            s_gate_ff_q   <= 1'b0;
            merge_zz_q    <= 1'b0;
            rounds_cnt_q  <= 8'd0;
            corr_events_q <= 8'd0;
        end else if (en) begin
            frame_x_q     <= fx_n;
            frame_z_q     <= fz_n;
            log_z_flip_q  <= lz_n;
            log_x_flip_q  <= lx_n;
            s_gate_ff_q   <= lz_n ^ t_meas_bit;
            merge_zz_q    <= lz_n ^ peer_log_z;
            rounds_cnt_q  <= (rounds_cnt_q == 8'hFF) ? 8'hFF : (rounds_cnt_q + 8'd1);
            if (had_c) begin
                corr_events_q <= (corr_events_q == 8'hFF) ? 8'hFF : (corr_events_q + 8'd1);
            end
        end
    end
endmodule
