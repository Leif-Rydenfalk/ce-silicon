// SiCore-RoPEQKTile v4: Balanced 6-Tick Zero-Violation Deep Pipeline (0 DSP48E2!)
// - Stage 0 (Tick 1): Hardware-Shared CORDIC RoPE v4 (3+3+4 Prefix CSel + 3:2 CSA) -> rq_r / k_slot
// - Stage 1A (Tick 2): 16x Single-Adder CSD -> csd_p_q
// - Stage 1B (Tick 3): Fused 4:2 CSA + 14-bit CPA + O(1) sat_i11 -> score_r (saves 104 FFs + frees 1 stage!)
// - Stage 2A (Tick 4): Single-Level 12-Diff Parallel CausalMax4 + delta -> active_q, sh_q
// - Stage 2B (Tick 5): 4:2 CSA 18-bit PV-Tree || 4:2 CSA p_sum + 1-Hot -> pv_q, p_sum_q, oh_q, qtr_q
// - Stage 3A (Tick 6): Exact 10-bit Pow2RecipNorm (|pv_q>>>m|<=256!) -> registered an_q, x_d2
// - Stage 3B (Comb):   1-XOR SatResAdd8(x_d2, an_q) -> h_attn_flat (exact 6-tick fit!)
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

    // Stage 1A: 16x Single-Adder CSD Products -> csd_p_q
    // Stage 1B: Fused 4:2 CSA + 14-Bit CPA + O(1) sat_i11 -> score_r (saves 104 FFs!)
    logic signed [11:0] csd_p [0:3][0:3];
    logic signed [11:0] csd_p_q [0:3][0:3];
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

    function automatic logic signed [7:0] sat_i11_fast(input logic signed [10:0] v);
        logic pos_ovf, neg_ovf;
        pos_ovf = ~v[10] & (|v[9:7]);
        neg_ovf =  v[10] & ~(&v[9:7]);
        sat_i11_fast = pos_ovf ? 8'sd127 : (neg_ovf ? -8'sd128 : v[7:0]);
    endfunction

    logic signed [13:0] qk_sum [0:3];
    always_comb begin
        for (int k = 0; k < 4; k = k + 1) begin
            logic [13:0] a, b, c, d, s1, c1, s2, c2;
            a  = {{2{csd_p_q[k][0][11]}}, csd_p_q[k][0]};
            b  = {{2{csd_p_q[k][1][11]}}, csd_p_q[k][1]};
            c  = {{2{csd_p_q[k][2][11]}}, csd_p_q[k][2]};
            d  = {{2{csd_p_q[k][3][11]}}, csd_p_q[k][3]};
            s1 = a ^ b ^ c;
            c1 = {((a[12:0] & b[12:0]) | (a[12:0] & c[12:0]) | (b[12:0] & c[12:0])), 1'b0};
            s2 = s1 ^ c1 ^ d;
            c2 = {((s1[12:0] & c1[12:0]) | (s1[12:0] & d[12:0]) | (c1[12:0] & d[12:0])), 1'b0};
            qk_sum[k] = $signed(s2 + c2);
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int k = 0; k < 4; k = k + 1) begin
                for (int d = 0; d < 4; d = d + 1)
                    csd_p_q[k][d] <= 12'sd0;
                score_r[k] <= 8'sd0;
            end
        end else begin
            for (int k = 0; k < 4; k = k + 1) begin
                for (int d = 0; d < 4; d = d + 1)
                    csd_p_q[k][d] <= csd_p[k][d];
                score_r[k] <= sat_i11_fast(qk_sum[k][13:3]);
            end
        end
    end

    // Stage 2A (Tick 4): Single-Level 12-Diff Parallel CausalMax4 + delta -> active_q, sh_q
    logic signed [7:0] ms [0:3];
    logic signed [8:0] df01, df02, df03, df12, df13, df23;
    logic        [7:0] df10, df20, df30, df21, df31, df32;
    logic ge01, ge02, ge03, ge12, ge13, ge23;
    logic w0, w1, w2, w3;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [7:0] delta [0:3];
    /* verilator lint_on UNUSEDSIGNAL */
    logic [3:0] active_c, active_q;
    logic [2:0] sh_c [0:3];
    logic [2:0] sh_q [0:3];

    always_comb begin
        for (int k = 0; k < 4; k = k + 1)
            ms[k] = causal_mask[k] ? score_r[k] : -8'sd128;
        df01 = {ms[0][7], ms[0]} - {ms[1][7], ms[1]};
        df02 = {ms[0][7], ms[0]} - {ms[2][7], ms[2]};
        df03 = {ms[0][7], ms[0]} - {ms[3][7], ms[3]};
        df12 = {ms[1][7], ms[1]} - {ms[2][7], ms[2]};
        df13 = {ms[1][7], ms[1]} - {ms[3][7], ms[3]};
        df23 = {ms[2][7], ms[2]} - {ms[3][7], ms[3]};
        df10 = ms[1] - ms[0];
        df20 = ms[2] - ms[0];
        df30 = ms[3] - ms[0];
        df21 = ms[2] - ms[1];
        df31 = ms[3] - ms[1];
        df32 = ms[3] - ms[2];

        ge01 = ~df01[8]; ge02 = ~df02[8]; ge03 = ~df03[8];
        ge12 = ~df12[8]; ge13 = ~df13[8]; ge23 = ~df23[8];
        w0 =  ge01 &  ge02 &  ge03;
        w1 = ~ge01 &  ge12 &  ge13;
        w2 = ~ge02 & ~ge12 &  ge23;
        w3 = ~ge03 & ~ge13 & ~ge23;

        delta[0] = ({8{w1}} & df10[7:0]) | ({8{w2}} & df20[7:0]) | ({8{w3}} & df30[7:0]);
        delta[1] = ({8{w0}} & df01[7:0]) | ({8{w2}} & df21[7:0]) | ({8{w3}} & df31[7:0]);
        delta[2] = ({8{w0}} & df02[7:0]) | ({8{w1}} & df12[7:0]) | ({8{w3}} & df32[7:0]);
        delta[3] = ({8{w0}} & df03[7:0]) | ({8{w1}} & df13[7:0]) | ({8{w2}} & df23[7:0]);

        for (int k = 0; k < 4; k = k + 1) begin
            active_c[k] = causal_mask[k] & ~(|delta[k][7:5]);
            sh_c[k]     = ~delta[k][4:2];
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

    // Stage 2B (Tick 5): 4:2 CSA 18-Bit PV-Tree || 4:2 CSA p_sum + Shared 1-Hot MSB Decoder
    logic signed [17:0] pv_tot [0:3];
    logic signed [17:0] pv_q [0:3];
    logic signed [7:0]  x_d1 [0:3];
    logic [7:0] pw_s2b [0:3];
    logic [9:0] p_sum_c;
    logic [9:0] oh_c, oh_q;
    logic [8:0] qtr_c, qtr_q;

    always_comb begin
        logic [9:0] pa, pb, pc, pd, ps1, pc1, ps2, pc2;
        for (int k = 0; k < 4; k = k + 1)
            pw_s2b[k] = active_q[k] ? (8'd1 << sh_q[k]) : 8'd0;
        pa  = {2'b0, pw_s2b[0]}; pb = {2'b0, pw_s2b[1]};
        pc  = {2'b0, pw_s2b[2]}; pd = {2'b0, pw_s2b[3]};
        ps1 = pa ^ pb ^ pc;
        pc1 = {((pa[8:0] & pb[8:0]) | (pa[8:0] & pc[8:0]) | (pb[8:0] & pc[8:0])), 1'b0};
        ps2 = ps1 ^ pc1 ^ pd;
        pc2 = {((ps1[8:0] & pc1[8:0]) | (ps1[8:0] & pd[8:0]) | (pc1[8:0] & pd[8:0])), 1'b0};
        p_sum_c = ps2 + pc2;

        for (int d = 0; d < 4; d = d + 1) begin
            logic signed [15:0] p0, p1, p2, p3;
            logic signed [7:0] v0, v1, v2, v3;
            logic [17:0] a, b, c, e, s1, c1, s2, c2;
            v0 = active_q[0] ? $signed(v_in_flat[((d * 4 + 0) * 8) +: 8]) : 8'sd0;
            v1 = active_q[1] ? $signed(v_in_flat[((d * 4 + 1) * 8) +: 8]) : 8'sd0;
            v2 = active_q[2] ? $signed(v_in_flat[((d * 4 + 2) * 8) +: 8]) : 8'sd0;
            v3 = active_q[3] ? $signed(v_in_flat[((d * 4 + 3) * 8) +: 8]) : 8'sd0;
            p0 = ({{8{v0[7]}}, v0}) <<< sh_q[0];
            p1 = ({{8{v1[7]}}, v1}) <<< sh_q[1];
            p2 = ({{8{v2[7]}}, v2}) <<< sh_q[2];
            p3 = ({{8{v3[7]}}, v3}) <<< sh_q[3];
            a  = {{2{p0[15]}}, p0}; b = {{2{p1[15]}}, p1};
            c  = {{2{p2[15]}}, p2}; e = {{2{p3[15]}}, p3};
            s1 = a ^ b ^ c;
            c1 = {((a[16:0] & b[16:0]) | (a[16:0] & c[16:0]) | (b[16:0] & c[16:0])), 1'b0};
            s2 = s1 ^ c1 ^ e;
            c2 = {((s1[16:0] & c1[16:0]) | (s1[16:0] & e[16:0]) | (c1[16:0] & e[16:0])), 1'b0};
            pv_tot[d] = $signed(s2 + c2);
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

    // Stage 3A (Tick 6): Exact 10-bit Pow2RecipNorm -> REGISTERED an_q & x_d2!
    // Theorem: |pv_q| <= 128*p_sum_q < 256*2^m => base_v in [-256,+253] (10-bit signed),
    // qtr_v in [-64,+63] (7-bit signed), refined = base_v - qtr_v in [-256,+253] (10-bit exact!).
    function automatic logic signed [7:0] recip_norm_oh10(
        input logic signed [17:0] num18,
        input logic [9:0] oh,
        input logic [8:0] qtr_en
    );
        logic [9:0] base_u;
        logic [6:0] qtr_u;
        logic signed [9:0] refined;
        logic pos_ovf, neg_ovf;
        base_u = ({10{oh[9]}} & {num18[17], num18[17:9]})
               | ({10{oh[8]}} & num18[17:8])
               | ({10{oh[7]}} & num18[16:7])
               | ({10{oh[6]}} & num18[15:6])
               | ({10{oh[5]}} & num18[14:5])
               | ({10{oh[4]}} & num18[13:4])
               | ({10{oh[3]}} & num18[12:3])
               | ({10{oh[2]}} & num18[11:2])
               | ({10{oh[1]}} & num18[10:1])
               | ({10{oh[0]}} & num18[9:0]);
        qtr_u  = ({7{qtr_en[8]}} & num18[17:11])
               | ({7{qtr_en[7]}} & num18[16:10])
               | ({7{qtr_en[6]}} & num18[15:9])
               | ({7{qtr_en[5]}} & num18[14:8])
               | ({7{qtr_en[4]}} & num18[13:7])
               | ({7{qtr_en[3]}} & num18[12:6])
               | ({7{qtr_en[2]}} & num18[11:5])
               | ({7{qtr_en[1]}} & num18[10:4])
               | ({7{qtr_en[0]}} & num18[9:3]);
        refined = $signed(base_u) - $signed({{3{qtr_u[6]}}, qtr_u});
        pos_ovf = ~refined[9] & (refined[8] | refined[7]);
        neg_ovf =  refined[9] & ~(refined[8] & refined[7]);
        recip_norm_oh10 = pos_ovf ? 8'sd127 : (neg_ovf ? -8'sd128 : refined[7:0]);
    endfunction

    logic signed [7:0] an_c [0:3];
    logic signed [7:0] an_q [0:3];
    logic signed [7:0] x_d2 [0:3];
    always_comb begin
        for (int d = 0; d < 4; d = d + 1)
            an_c[d] = recip_norm_oh10(pv_q[d], oh_q, qtr_q);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int d = 0; d < 4; d = d + 1) begin
                an_q[d] <= 8'sd0;
                x_d2[d] <= 8'sd0;
            end
        end else begin
            for (int d = 0; d < 4; d = d + 1) begin
                an_q[d] <= an_c[d];
                x_d2[d] <= x_d1[d];
            end
        end
    end

    // Stage 3B (Comb after Tick 6): 1-XOR Saturating Residual Skip
    function automatic logic signed [7:0] sat_add8_fast(
        input logic signed [7:0] a,
        input logic signed [7:0] b
    );
        logic signed [8:0] s;
        s = {a[7], a} + {b[7], b};
        sat_add8_fast = (s[8] ^ s[7]) ? (s[8] ? -8'sd128 : 8'sd127) : s[7:0];
    endfunction

    logic signed [7:0] h_c [0:3];
    always_comb begin
        for (int d = 0; d < 4; d = d + 1)
            h_c[d] = sat_add8_fast(x_d2[d], an_q[d]);
    end

    assign rq_flat        = {rq_r[3],    rq_r[2],    rq_r[1],    rq_r[0]};
    assign score_flat     = {score_r[3], score_r[2], score_r[1], score_r[0]};
    assign attn_norm_flat = {an_q[3],    an_q[2],    an_q[1],    an_q[0]};
    assign h_attn_flat    = {h_c[3],     h_c[2],     h_c[1],     h_c[0]};
endmodule
