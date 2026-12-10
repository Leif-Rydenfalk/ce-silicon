// Pure-RTL Zero-Multiplier Lossless Integer Lifting Haar Wavelet + Soft-Threshold Denoiser
module haar_wavelet_denoise4 (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              en,
    input  logic signed [7:0] x0, x1, x2, x3,
    input  logic        [7:0] thr,
    output logic signed [7:0] s0_q, s1_q,
    output logic signed [8:0] d0_q, d1_q,
    output logic        [1:0] denoise_mask_q
);
    logic signed [8:0] d0_c, d1_c;
    logic signed [7:0] s0_c, s1_c;
    logic        [8:0] abs0, abs1;
    logic        [7:0] a0_sat, a1_sat;
    logic        [1:0] m_c;

    always_comb begin
        d0_c   = {x1[7], x1} - {x0[7], x0};
        d1_c   = {x3[7], x3} - {x2[7], x2};
        s0_c   = x0 + d0_c[8:1];
        s1_c   = x2 + d1_c[8:1];
        abs0   = d0_c[8] ? (-d0_c) : d0_c;
        abs1   = d1_c[8] ? (-d1_c) : d1_c;
        a0_sat = abs0[8] ? 8'hFF : abs0[7:0];
        a1_sat = abs1[8] ? 8'hFF : abs1[7:0];
        m_c[0] = (a0_sat >= thr);
        m_c[1] = (a1_sat >= thr);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s0_q <= 8'sd0; s1_q <= 8'sd0;
            d0_q <= 9'sd0; d1_q <= 9'sd0;
            denoise_mask_q <= 2'd0;
        end else if (en) begin
            s0_q <= s0_c; s1_q <= s1_c;
            d0_q <= d0_c; d1_q <= d1_c;
            denoise_mask_q <= m_c;
        end
    end
endmodule
