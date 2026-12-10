// Pure-RTL Zero-Multiplier Lossless Integer Lifting Haar Wavelet + Soft-Threshold Denoiser (v2)
// Zero-latency algebraic identities:
//   s = x0 + floor((x1 - x0)/2) === floor((x0 + x1)/2)  (parallel 1-adder!)
//   |x1 - x0| >= thr  <=>  (x1 - x0 - thr >= 0) | (x0 - x1 - thr >= 0) via parallel 3:2 CSAs!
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
    // Parallel difference & sum (exact lifting identity: s = (x0 + x1) >>> 1)
    wire signed [8:0] d0_c   = {x1[7], x1} - {x0[7], x0};
    wire signed [8:0] d1_c   = {x3[7], x3} - {x2[7], x2};
    /* verilator lint_off UNUSEDSIGNAL */
    wire signed [8:0] sum0_c = {x0[7], x0} + {x1[7], x1};
    wire signed [8:0] sum1_c = {x2[7], x2} + {x3[7], x3};
    /* verilator lint_on UNUSEDSIGNAL */
    wire signed [7:0] s0_c   = sum0_c[8:1];
    wire signed [7:0] s1_c   = sum1_c[8:1];

    // Parallel 3:2 CSA threshold compare: |x1 - x0| >= thr (exact for all i8 x i8 x u8)
    wire [9:0] p0_a = {{2{x1[7]}}, x1};
    wire [9:0] p0_b = {{2{~x0[7]}}, ~x0};
    wire [9:0] p0_c = {2'b11, ~thr};
    wire [9:0] p0_s = p0_a ^ p0_b ^ p0_c;

    wire [9:0] n0_a = {{2{x0[7]}}, x0};
    wire [9:0] n0_b = {{2{~x1[7]}}, ~x1};
    wire [9:0] n0_s = n0_a ^ n0_b ^ p0_c;

    wire [9:0] p1_a = {{2{x3[7]}}, x3};
    wire [9:0] p1_b = {{2{~x2[7]}}, ~x2};
    wire [9:0] p1_s = p1_a ^ p1_b ^ p0_c;

    wire [9:0] n1_a = {{2{x2[7]}}, x2};
    wire [9:0] n1_b = {{2{~x3[7]}}, ~x3};
    wire [9:0] n1_s = n1_a ^ n1_b ^ p0_c;

    /* verilator lint_off UNUSEDSIGNAL */
    wire [9:0] p0_maj = (p0_a & p0_b) | (p0_b & p0_c) | (p0_a & p0_c);
    wire [9:0] n0_maj = (n0_a & n0_b) | (n0_b & p0_c) | (n0_a & p0_c);
    wire [9:0] p1_maj = (p1_a & p1_b) | (p1_b & p0_c) | (p1_a & p0_c);
    wire [9:0] n1_maj = (n1_a & n1_b) | (n1_b & p0_c) | (n1_a & p0_c);
    wire [9:0] t0_p   = p0_s + {p0_maj[8:0], 1'b0} + 10'd2;
    wire [9:0] t0_n   = n0_s + {n0_maj[8:0], 1'b0} + 10'd2;
    wire [9:0] t1_p   = p1_s + {p1_maj[8:0], 1'b0} + 10'd2;
    wire [9:0] t1_n   = n1_s + {n1_maj[8:0], 1'b0} + 10'd2;
    /* verilator lint_on UNUSEDSIGNAL */

    wire [1:0] m_c = {((~t1_p[9]) | (~t1_n[9])), ((~t0_p[9]) | (~t0_n[9]))};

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
