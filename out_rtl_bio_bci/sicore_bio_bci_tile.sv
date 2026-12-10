// Top-level SiCore-BioBciTile (HaarLift4 + 4-ch L1-NEO Spike Detector + 2D Motor-Intent Decoder)
module sicore_bio_bci_tile (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              en,
    input  logic signed [7:0] hx0, hx1, hx2, hx3,
    input  logic        [7:0] haar_thr,
    input  logic signed [7:0] ch0, ch1, ch2, ch3,
    input  logic        [7:0] spike_thr,
    input  logic        [1:0] wx0, wx1, wx2, wx3,
    input  logic        [1:0] wy0, wy1, wy2, wy3,
    input  logic        [2:0] click_thr,
    output logic signed [7:0] s0_q, s1_q,
    output logic signed [8:0] d0_q, d1_q,
    output logic        [1:0] denoise_mask_q,
    output logic        [3:0] spike_mask_q,
    output logic        [2:0] spike_cnt_q,
    output logic        [7:0] peak_neo_q,
    output logic signed [7:0] vx_q, vy_q,
    output logic              click_q,
    output logic        [7:0] total_spikes_q
);
    haar_wavelet_denoise4 u_haar (
        .clk(clk), .rst_n(rst_n), .en(en),
        .x0(hx0), .x1(hx1), .x2(hx2), .x3(hx3), .thr(haar_thr),
        .s0_q(s0_q), .s1_q(s1_q), .d0_q(d0_q), .d1_q(d1_q), .denoise_mask_q(denoise_mask_q)
    );
    neo_spike_detect4 u_neo (
        .clk(clk), .rst_n(rst_n), .en(en),
        .ch0(ch0), .ch1(ch1), .ch2(ch2), .ch3(ch3), .spike_thr(spike_thr),
        .spike_mask_q(spike_mask_q), .spike_cnt_q(spike_cnt_q), .peak_neo_q(peak_neo_q)
    );
    motor_intent_dec4 u_mot (
        .clk(clk), .rst_n(rst_n), .en(en),
        .spike_mask(spike_mask_q),
        .wx0(wx0), .wx1(wx1), .wx2(wx2), .wx3(wx3),
        .wy0(wy0), .wy1(wy1), .wy2(wy2), .wy3(wy3),
        .click_thr(click_thr),
        .vx_q(vx_q), .vy_q(vy_q), .click_q(click_q), .total_spikes_q(total_spikes_q)
    );
endmodule
