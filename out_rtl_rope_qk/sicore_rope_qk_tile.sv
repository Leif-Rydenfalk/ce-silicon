// SiCore-RoPEQKTile: Raw (Q, K, V) -> CORDIC RoPE -> 4-Slot K-Cache -> CSD Q*K^T ->
// Causal FlashAttention -> Pow2RecipNorm18 -> Residual Skip (0 multipliers, 0 dividers, 0 DSP48E2!)
module sicore_rope_qk_tile (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [31:0] q_in_flat,
    input  logic [4:0]  pos_q_lo,
    input  logic [4:0]  pos_q_hi,
    input  logic [31:0] k_in_flat,
    input  logic [4:0]  pos_k_lo,
    input  logic [4:0]  pos_k_hi,
    input  logic        k_we,
    input  logic [1:0]  k_waddr,
    input  logic [31:0] x_in_flat,
    input  logic [3:0]  causal_mask,
    input  logic [127:0] v_in_flat,
    output logic [31:0] rq_flat,
    output logic [31:0] score_flat,
    output logic [9:0]  p_sum_q,
    output logic [31:0] attn_norm_flat,
    output logic [31:0] h_attn_flat
);
    // Stage 0: Hardware-Shared Shift-Add CORDIC RoPE on Q (`k_we=0`) & K (`k_we=1`)
    logic [31:0] rope_in_flat;
    logic [4:0]  rope_ang_lo, rope_ang_hi;
    logic signed [7:0] rot_c [0:3];
    logic signed [7:0] rq_r [0:3];
    logic signed [7:0] k_slot [0:3][0:3];

    assign rope_in_flat = k_we ? k_in_flat : q_in_flat;
    assign rope_ang_lo  = k_we ? pos_k_lo  : pos_q_lo;
    assign rope_ang_hi  = k_we ? pos_k_hi  : pos_q_hi;

    rope_cordic_pair8 u_rp0 (.x_in(rope_in_flat[7:0]),   .y_in(rope_in_flat[15:8]),  .angle(rope_ang_lo), .x_out(rot_c[0]), .y_out(rot_c[1]));
    rope_cordic_pair8 u_rp1 (.x_in(rope_in_flat[23:16]), .y_in(rope_in_flat[31:24]), .angle(rope_ang_hi), .x_out(rot_c[2]), .y_out(rot_c[3]));

    integer si, di;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (di = 0; di < 4; di = di + 1) rq_r[di] <= 8'sd0;
            for (si = 0; si < 4; si = si + 1)
                for (di = 0; di < 4; di = di + 1)
                    k_slot[si][di] <= 8'sd0;
        end else if (k_we) begin
            for (di = 0; di < 4; di = di + 1) k_slot[k_waddr][di] <= rot_c[di];
        end else begin
            for (di = 0; di < 4; di = di + 1) rq_r[di] <= rot_c[di];
        end
    end

    // Stage 1: Zero-Multiplier 2-Term CSD Q*K^T Score Matrix
    logic signed [11:0] csd_p [0:3][0:3];
    logic signed [7:0]  score_r [0:3];
    genvar gk, gd;
    generate
        for (gk = 0; gk < 4; gk = gk + 1) begin : g_qk
            for (gd = 0; gd < 4; gd = gd + 1) begin : g_qkd
                qk_csd_mul4x8 u_csd (
                    .q4(rq_r[gd][7:4]),
                    .k8(k_slot[gk][gd]),
                    .prod12(csd_p[gk][gd])
                );
            end
        end
    endgenerate

    function automatic logic signed [7:0] sat_i11(input logic signed [10:0] v);
        if (v > 11'sd127)       sat_i11 = 8'sd127;
        else if (v < -11'sd128) sat_i11 = -8'sd128;
        else                    sat_i11 = v[7:0];
    endfunction

    logic signed [13:0] qk_sum [0:3];
    always_comb begin
        for (int k = 0; k < 4; k = k + 1) begin
            qk_sum[k] = {{2{csd_p[k][0][11]}}, csd_p[k][0]}
                      + {{2{csd_p[k][1][11]}}, csd_p[k][1]}
                      + {{2{csd_p[k][2][11]}}, csd_p[k][2]}
                      + {{2{csd_p[k][3][11]}}, csd_p[k][3]};
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int k = 0; k < 4; k = k + 1) score_r[k] <= 8'sd0;
        end else begin
            for (int k = 0; k < 4; k = k + 1) score_r[k] <= sat_i11(qk_sum[k][13:3]);
        end
    end

    // Stage 2: Causal FlashAttention (0 multipliers)
    logic signed [7:0] ms [0:3];
    logic signed [7:0] m01, m23, s_max;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [7:0] delta [0:3];
    /* verilator lint_on UNUSEDSIGNAL */
    logic [7:0] pw [0:3];
    logic signed [17:0] pv_tot [0:3];
    logic signed [17:0] pv_q [0:3];
    logic signed [7:0]  x_d1 [0:3];

    always_comb begin
        for (int k = 0; k < 4; k = k + 1)
            ms[k] = causal_mask[k] ? score_r[k] : -8'sd128;
        m01   = (ms[0] >= ms[1]) ? ms[0] : ms[1];
        m23   = (ms[2] >= ms[3]) ? ms[2] : ms[3];
        s_max = (m01 >= m23) ? m01 : m23;
        for (int k = 0; k < 4; k = k + 1) begin
            delta[k] = s_max - ms[k];
            pw[k] = (causal_mask[k] && (delta[k][7:5] == 3'b000)) ? (8'd128 >> delta[k][4:2]) : 8'd0;
        end
        for (int d = 0; d < 4; d = d + 1) begin
            logic signed [17:0] acc;
            acc = 18'sd0;
            for (int k = 0; k < 4; k = k + 1) begin
                logic signed [7:0] vdk;
                logic signed [15:0] pvt;
                vdk = v_in_flat[((d * 4 + k) * 8) +: 8];
                if (causal_mask[k] && (delta[k][7:5] == 3'b000))
                    pvt = ({{8{vdk[7]}}, vdk}) <<< (3'd7 - delta[k][4:2]);
                else
                    pvt = 16'sd0;
                acc = acc + {{2{pvt[15]}}, pvt};
            end
            pv_tot[d] = acc;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            p_sum_q <= 10'd0;
            for (int d = 0; d < 4; d = d + 1) begin
                pv_q[d] <= 18'sd0;
                x_d1[d] <= 8'sd0;
            end
        end else begin
            p_sum_q <= {2'b0, pw[0]} + {2'b0, pw[1]} + {2'b0, pw[2]} + {2'b0, pw[3]};
            for (int d = 0; d < 4; d = d + 1) begin
                pv_q[d] <= pv_tot[d];
                x_d1[d] <= x_in_flat[d*8 +: 8];
            end
        end
    end

    // Stage 3: Zero-Divider Pow2RecipNorm18 + Saturating Residual Skip
    function automatic logic signed [7:0] pow2_recip_norm18(
        input logic signed [17:0] num18,
        input logic [9:0] den10
    );
        logic [3:0] msb;
        logic half_bit;
        logic signed [17:0] q_base, q_ref;
        if (den10 == 10'd0) begin
            pow2_recip_norm18 = 8'sd0;
        end else begin
            if      (den10[9]) begin msb = 4'd9; half_bit = den10[8]; end
            else if (den10[8]) begin msb = 4'd8; half_bit = den10[7]; end
            else if (den10[7]) begin msb = 4'd7; half_bit = den10[6]; end
            else if (den10[6]) begin msb = 4'd6; half_bit = den10[5]; end
            else if (den10[5]) begin msb = 4'd5; half_bit = den10[4]; end
            else if (den10[4]) begin msb = 4'd4; half_bit = den10[3]; end
            else if (den10[3]) begin msb = 4'd3; half_bit = den10[2]; end
            else if (den10[2]) begin msb = 4'd2; half_bit = den10[1]; end
            else if (den10[1]) begin msb = 4'd1; half_bit = den10[0]; end
            else               begin msb = 4'd0; half_bit = 1'b0;     end
            q_base = num18 >>> msb;
            q_ref  = half_bit ? (q_base - (q_base >>> 2)) : q_base;
            if (q_ref > 18'sd127)       pow2_recip_norm18 = 8'sd127;
            else if (q_ref < -18'sd128) pow2_recip_norm18 = -8'sd128;
            else                        pow2_recip_norm18 = q_ref[7:0];
        end
    endfunction

    function automatic logic signed [7:0] sat_add8(
        input logic signed [7:0] a,
        input logic signed [7:0] b
    );
        logic signed [8:0] s;
        s = {a[7], a} + {b[7], b};
        if (s > 9'sd127)       sat_add8 = 8'sd127;
        else if (s < -9'sd128) sat_add8 = -8'sd128;
        else                   sat_add8 = s[7:0];
    endfunction

    logic signed [7:0] norm_c [0:3];
    logic signed [7:0] h_r [0:3];
    always_comb begin
        for (int d = 0; d < 4; d = d + 1) norm_c[d] = pow2_recip_norm18(pv_q[d], p_sum_q);
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int d = 0; d < 4; d = d + 1) h_r[d] <= 8'sd0;
        end else begin
            for (int d = 0; d < 4; d = d + 1) h_r[d] <= sat_add8(x_d1[d], norm_c[d]);
        end
    end

    always_comb begin
        for (int d = 0; d < 4; d = d + 1) begin
            rq_flat[d*8 +: 8]        = rq_r[d];
            score_flat[d*8 +: 8]     = score_r[d];
            attn_norm_flat[d*8 +: 8] = norm_c[d];
            h_attn_flat[d*8 +: 8]    = h_r[d];
        end
    end
endmodule
