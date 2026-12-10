// Pure-RTL Zero-Latency Hardware Pauli-Frame Register + T-Gate Feedforward + Lattice Surgery ZZ (v2)
// Exact incremental parity invariant: log_z_flip_q === frame_x_q[0]^frame_x_q[3]^frame_x_q[6]
// + 4+4 split saturating counters + continuous assign (0 iverilog sorry: lines)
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
    wire [8:0] fx_n = frame_x_q ^ corr_x;
    wire [8:0] fz_n = frame_z_q ^ corr_z;

    // Balanced 2-level incremental logical parity (exact invariant from reset=0)
    wire       cz_par = (corr_x[0] ^ corr_x[3]) ^ corr_x[6];
    wire       cx_par = (corr_z[0] ^ corr_z[1]) ^ corr_z[2];
    wire       lz_n   = log_z_flip_q ^ cz_par;
    wire       lx_n   = log_x_flip_q ^ cx_par;
    wire       s_ff_n = (log_z_flip_q ^ t_meas_bit) ^ cz_par;
    wire       mzz_n  = (log_z_flip_q ^ peer_log_z) ^ cz_par;
    wire       had_c  = (|corr_x) | (|corr_z);

    // 4+4 Carry-Select saturating incrementers
    wire [4:0] rnd_lo = {1'b0, rounds_cnt_q[3:0]} + 5'd1;
    wire       rnd_sat = &rounds_cnt_q;
    wire [7:0] rnd_n = rnd_sat ? 8'hFF : {(rnd_lo[4] ? (rounds_cnt_q[7:4] + 4'd1) : rounds_cnt_q[7:4]), rnd_lo[3:0]};

    wire [4:0] evt_lo = {1'b0, corr_events_q[3:0]} + 5'd1;
    wire       evt_sat = &corr_events_q;
    wire [7:0] evt_inc = evt_sat ? 8'hFF : {(evt_lo[4] ? (corr_events_q[7:4] + 4'd1) : corr_events_q[7:4]), evt_lo[3:0]};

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
            s_gate_ff_q   <= s_ff_n;
            merge_zz_q    <= mzz_n;
            rounds_cnt_q  <= rnd_n;
            if (had_c) begin
                corr_events_q <= evt_inc;
            end
        end
    end
endmodule
