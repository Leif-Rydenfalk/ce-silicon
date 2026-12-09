// SiCore-RoPEQKTile v3: Deep-Pipelined Raw (Q, K, V) -> CORDIC RoPE -> 4-Slot K-Cache ->
// Stage 1A (16x Single-Adder CSD -> csd_p_q) -> Stage 1B (p01_q/p23_q) -> Stage 1C (score_r) ->
// Stage 2A (CausalMax4 + delta -> active_q/sh_q) -> Stage 2B (PV-Tree || p_sum+1-Hot) -> Pow2RecipNorm18 + Res
// Exact 6-tick fit inside unmodified tb_sicore_rope_qk_tile.sv & sim_main.cpp (0 DSP48E2!)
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

    // Stage 1A: 16x Single-Adder Zero-Multiplier 2-Term CSD Products -> Pipeline Regs (`csd_p_q`)
    // Stage 1B: Pairwise 13-Bit Partial Sums (`qk_p01_q`, `qk_p23_q`)
    // Stage 1C: Final 14-Bit Q*K^T Sum + Saturating Score Register (`score_r`)
    logic signed [11:0] csd_p [0:3][0:3];
    logic signed [11:0] csd_p_q [0:3][0:3];
    logic signed [12:0] qk_p01_c [0:3];
    logic signed [12:0] qk_p23_c [0:3];
    logic signed [12:0] qk_p01_q [0:3];
    logic signed [12:0] qk_p23_q [0:3];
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
            qk_p01_c[k] = {csd_p_q[k][0][11], csd_p_q[k][0]} + {csd_p_q[k][1][11], csd_p_q[k][1]};
            qk_p23_c[k] = {csd_p_q[k][2][11], csd_p_q[k][2]} + {csd_p_q[k][3][11], csd_p_q[k][3]};
            qk_sum[k]   = {qk_p01_q[k][12], qk_p01_q[k]} + {qk_p23_q[k][12], qk_p23_q[k]};
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int k = 0; k < 4; k = k + 1) begin
                for (int d = 0; d < 4; d = d + 1)
                    csd_p_q[k][d] <= 12'sd0;
                qk_p01_q[k] <= 13'sd0;
                qk_p23_q[k] <= 13'sd0;
                score_r[k]  <= 8'sd0;
            end
        end else begin
            for (int k = 0; k < 4; k = k + 1) begin
                for (int d = 0; d < 4; d = d + 1)
                    csd_p_q[k][d] <= csd_p[k][d];
                qk_p01_q[k] <= qk_p01_c[k];
                qk_p23_q[k] <= qk_p23_c[k];
                score_r[k]  <= sat_i11(qk_sum[k][13:3]);
            end
        end
    end

    // Stage 2A: CausalMax4 + Exp2 Shift-Amount Pipeline Register (4-way p_sum moved to Stage 2B!)
    logic signed [7:0] ms [0:3];
    logic signed [7:0] m01, m23, s_max;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [7:0] delta [0:3];
    /* verilator lint_on UNUSEDSIGNAL */
    logic [3:0] active_c, active_q;
    logic [2:0] sh_c [0:3];
    logic [2:0] sh_q [0:3];

    always_comb begin
        for (int k = 0; k < 4; k = k + 1)
            ms[k] = causal_mask[k] ? score_r[k] : -8'sd128;
        m01   = (ms[0] >= ms[1]) ? ms[0] : ms[1];
        m23   = (ms[2] >= ms[3]) ? ms[2] : ms[3];
        s_max = (m01 >= m23) ? m01 : m23;
        for (int k = 0; k < 4; k = k + 1) begin
            delta[k]    = s_max - ms[k];
            active_c[k] = causal_mask[k] && (delta[k][7:5] == 3'b000);
            sh_c[k]     = 3'd7 - delta[k][4:2];
        end
    end

    logic signed [7:0] x_d0 [0:3];
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            active_q <= 4'd0;
            for (int k = 0; k < 4; k = k + 1) begin
                sh_q[k] <= 3'd0;
                x_d0[k] <= 8'sd0;
            end
        end else begin
            active_q <= active_c;
            for (int k = 0; k < 4; k = k + 1) begin
                sh_q[k] <= sh_c[k];
                x_d0[k] <= x_in_flat[k*8 +: 8];
            end
        end
    end

    // Stage 2B: 16x Barrel-Shift P*V Balanced 4-Way Trees || Parallel 4-Way p_sum + Shared 1-Hot MSB Decoder
    logic signed [17:0] pv_tot [0:3];
    logic signed [17:0] pv_q [0:3];
    logic signed [7:0]  x_d1 [0:3];
    logic [7:0] pw_s2b [0:3];
    logic [9:0] p_sum_c;
    logic [9:0] oh_c, oh_q;
    logic [8:0] qtr_c, qtr_q;

    always_comb begin
        for (int k = 0; k < 4; k = k + 1)
            pw_s2b[k] = active_q[k] ? (8'd1 << sh_q[k]) : 8'd0;
        p_sum_c = ({2'b0, pw_s2b[0]} + {2'b0, pw_s2b[1]})
                + ({2'b0, pw_s2b[2]} + {2'b0, pw_s2b[3]});

        for (int d = 0; d < 4; d = d + 1) begin
            logic signed [15:0] p0, p1, p2, p3;
            logic signed [7:0] v0, v1, v2, v3;
            v0 = v_in_flat[((d * 4 + 0) * 8) +: 8];
            v1 = v_in_flat[((d * 4 + 1) * 8) +: 8];
            v2 = v_in_flat[((d * 4 + 2) * 8) +: 8];
            v3 = v_in_flat[((d * 4 + 3) * 8) +: 8];
            p0 = active_q[0] ? (({{8{v0[7]}}, v0}) <<< sh_q[0]) : 16'sd0;
            p1 = active_q[1] ? (({{8{v1[7]}}, v1}) <<< sh_q[1]) : 16'sd0;
            p2 = active_q[2] ? (({{8{v2[7]}}, v2}) <<< sh_q[2]) : 16'sd0;
            p3 = active_q[3] ? (({{8{v3[7]}}, v3}) <<< sh_q[3]) : 16'sd0;
            pv_tot[d] = ({{2{p0[15]}}, p0} + {{2{p1[15]}}, p1})
                      + ({{2{p2[15]}}, p2} + {{2{p3[15]}}, p3});
        end
        oh_c[9] = p_sum_c[9];
        oh_c[8] = p_sum_c[8] & ~p_sum_c[9];
        oh_c[7] = p_sum_c[7] & ~(|p_sum_c[9:8]);
        oh_c[6] = p_sum_c[6] & ~(|p_sum_c[9:7]);
        oh_c[5] = p_sum_c[5] & ~(|p_sum_c[9:6]);
        oh_c[4] = p_sum_c[4] & ~(|p_sum_c[9:5]);
        oh_c[3] = p_sum_c[3] & ~(|p_sum_c[9:4]);
        oh_c[2] = p_sum_c[2] & ~(|p_sum_c[9:3]);
        oh_c[1] = p_sum_c[1] & ~(|p_sum_c[9:2]);
        oh_c[0] = p_sum_c[0] & ~(|p_sum_c[9:1]);
        qtr_c   = oh_c[9:1] & p_sum_c[8:0];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            p_sum_q <= 10'd0;
            oh_q    <= 10'd0;
            qtr_q   <= 9'd0;
            for (int d = 0; d < 4; d = d + 1) begin
                pv_q[d] <= 18'sd0;
                x_d1[d] <= 8'sd0;
            end
        end else begin
            p_sum_q <= p_sum_c;
            oh_q    <= oh_c;
            qtr_q   <= qtr_c;
            for (int d = 0; d < 4; d = d + 1) begin
                pv_q[d] <= pv_tot[d];
                x_d1[d] <= x_d0[d];
            end
        end
    end

    // Stage 3: Shared 1-Hot Zero-Divider Pow2RecipNorm18 + Saturating Residual Skip
    function automatic logic signed [7:0] recip_norm_oh(
        input logic signed [17:0] num18,
        input logic [9:0] oh,
        input logic [8:0] qtr_en
    );
        logic signed [17:0] s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11;
        logic signed [17:0] base_v, qtr_v, refined;
        s0  = num18;       s1  = num18 >>> 1;  s2  = num18 >>> 2;  s3  = num18 >>> 3;
        s4  = num18 >>> 4; s5  = num18 >>> 5;  s6  = num18 >>> 6;  s7  = num18 >>> 7;
        s8  = num18 >>> 8; s9  = num18 >>> 9;  s10 = num18 >>> 10; s11 = num18 >>> 11;
        base_v = $signed(({18{oh[9]}} & s9) | ({18{oh[8]}} & s8) | ({18{oh[7]}} & s7)
               | ({18{oh[6]}} & s6) | ({18{oh[5]}} & s5) | ({18{oh[4]}} & s4)
               | ({18{oh[3]}} & s3) | ({18{oh[2]}} & s2) | ({18{oh[1]}} & s1) | ({18{oh[0]}} & s0));
        qtr_v  = $signed(({18{qtr_en[8]}} & s11) | ({18{qtr_en[7]}} & s10) | ({18{qtr_en[6]}} & s9)
               | ({18{qtr_en[5]}} & s8) | ({18{qtr_en[4]}} & s7) | ({18{qtr_en[3]}} & s6)
               | ({18{qtr_en[2]}} & s5) | ({18{qtr_en[1]}} & s4) | ({18{qtr_en[0]}} & s3));
        refined = base_v - qtr_v;
        if (refined > 18'sd127)       recip_norm_oh = 8'sd127;
        else if (refined < -18'sd128) recip_norm_oh = -8'sd128;
        else                          recip_norm_oh = refined[7:0];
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

    logic signed [7:0] an_c [0:3];
    logic signed [7:0] h_c  [0:3];
    always_comb begin
        for (int d = 0; d < 4; d = d + 1) begin
            an_c[d] = recip_norm_oh(pv_q[d], oh_q, qtr_q);
            h_c[d]  = sat_add8(x_d1[d], an_c[d]);
        end
    end

    assign rq_flat        = {rq_r[3],    rq_r[2],    rq_r[1],    rq_r[0]};
    assign score_flat     = {score_r[3], score_r[2], score_r[1], score_r[0]};
    assign attn_norm_flat = {an_c[3],    an_c[2],    an_c[1],    an_c[0]};
    assign h_attn_flat    = {h_c[3],     h_c[2],     h_c[1],     h_c[0]};
endmodule
