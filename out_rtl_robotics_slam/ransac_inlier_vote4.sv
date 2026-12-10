// Pure-RTL Zero-Multiplier 4-Correspondence RANSAC Geometric Consensus Engine v2
// Exact L1-Diamond Identity: |dx-hx|+|dy-hy|<=tol <=> (hx+hy)-tol <= dx+dy <= (hx+hy)+tol AND (hx-hy)-tol <= dx-dy <= (hx-hy)+tol!
// Zero abs_diff, zero negators, shared 3:2 CSA hypothesis bounds + 2-level 4-bit LUT popcount!
module ransac_inlier_vote4 (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              en,
    input  logic signed [7:0] dx0, dx1, dx2, dx3,
    input  logic signed [7:0] dy0, dy1, dy2, dy3,
    input  logic signed [7:0] hx, hy,
    input  logic        [7:0] tol,
    output logic        [3:0] inlier_mask_q,
    output logic        [2:0] inlier_cnt_q,
    output logic              pose_valid_q
);
    // Shared 10-bit signed hypothesis bounds (computed ONCE across all 4 correspondences!)
    wire signed [9:0] hx10  = {{2{hx[7]}}, hx};
    wire signed [9:0] hy10  = {{2{hy[7]}}, hy};
    wire signed [9:0] tol10 = {2'b00, tol};

    // 3:2 CSA for (hx + hy + tol), (hx + hy - tol), (hx - hy + tol), (hx - hy - tol)
    wire [9:0] h_hy_n = ~hy10;
    wire [9:0] h_tl_n = ~tol10;

    wire [9:0] s_pp = hx10 ^ hy10 ^ tol10;
    wire [9:0] c_pp = {((hx10[8:0] & hy10[8:0]) | (hx10[8:0] & tol10[8:0]) | (hy10[8:0] & tol10[8:0])), 1'b0};
    wire signed [9:0] h_sum_hi = $signed(s_pp + c_pp);

    wire [9:0] s_pm = hx10 ^ hy10 ^ h_tl_n;
    wire [9:0] c_pm = {((hx10[8:0] & hy10[8:0]) | (hx10[8:0] & h_tl_n[8:0]) | (hy10[8:0] & h_tl_n[8:0])), 1'b1};
    wire signed [9:0] h_sum_lo = $signed(s_pm + c_pm);

    wire [9:0] s_mp = hx10 ^ h_hy_n ^ tol10;
    wire [9:0] c_mp = {((hx10[8:0] & h_hy_n[8:0]) | (hx10[8:0] & tol10[8:0]) | (h_hy_n[8:0] & tol10[8:0])), 1'b1};
    wire signed [9:0] h_dif_hi = $signed(s_mp + c_mp);

    // Exact two's-complement identity: hx - hy - tol === ~(hy + tol + ~hx) (zero +2 adder!)
    wire [9:0] h_hx_n = ~hx10;
    wire [9:0] s_mm = hy10 ^ tol10 ^ h_hx_n;
    wire [9:0] c_mm = {((hy10[8:0] & tol10[8:0]) | (hy10[8:0] & h_hx_n[8:0]) | (tol10[8:0] & h_hx_n[8:0])), 1'b0};
    wire signed [9:0] h_dif_lo = $signed(~(s_mm + c_mm));

    wire signed [7:0] dx_v [0:3];
    wire signed [7:0] dy_v [0:3];
    assign dx_v[0] = dx0; assign dy_v[0] = dy0;
    assign dx_v[1] = dx1; assign dy_v[1] = dy1;
    assign dx_v[2] = dx2; assign dy_v[2] = dy2;
    assign dx_v[3] = dx3; assign dy_v[3] = dy3;

    wire [3:0] mask_c;
    genvar k;
    generate
        for (k = 0; k < 4; k = k + 1) begin : g_corr
            wire signed [9:0] x10 = {{2{dx_v[k][7]}}, dx_v[k]};
            wire signed [9:0] y10 = {{2{dy_v[k][7]}}, dy_v[k]};
            wire signed [9:0] p10 = x10 + y10;
            wire signed [9:0] q10 = x10 - y10;
            assign mask_c[k] = (p10 <= h_sum_hi) & (p10 >= h_sum_lo)
                             & (q10 <= h_dif_hi) & (q10 >= h_dif_lo);
        end
    endgenerate

    // Exact 2-level 4-bit LUT popcount + 2-gate >= 3 check
    wire p0 = mask_c[0] ^ mask_c[1]; wire g0 = mask_c[0] & mask_c[1];
    wire p1 = mask_c[2] ^ mask_c[3]; wire g1 = mask_c[2] & mask_c[3];
    wire [2:0] cnt_c = {g0 & g1, (g0 ^ g1) | (p0 & p1), p0 ^ p1};
    wire       pv_c  = cnt_c[2] | (cnt_c[1] & cnt_c[0]);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            inlier_mask_q <= 4'd0;
            inlier_cnt_q  <= 3'd0;
            pose_valid_q  <= 1'b0;
        end else if (en) begin
            inlier_mask_q <= mask_c;
            inlier_cnt_q  <= cnt_c;
            pose_valid_q  <= pv_c;
        end
    end
endmodule
