`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: SiCore-SparsePodTile
// True 2D 4x4 Product-Key Top-2 Router + Dual 4-Entry Hot-Expert CAM + 4x4 1.58-Bit Ternary CIM (0 Multipliers!)
module sicore_sparse_pod_tile (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        load_w,
    input  logic [31:0] sa_flat,
    input  logic [31:0] sb_flat,
    input  logic [15:0] cam_tags_flat,
    input  logic [3:0]  cam_valid,
    input  logic [31:0] w_trit_flat,
    input  logic [31:0] act_west_flat,
    output logic [3:0]  exp1_id,
    output logic [3:0]  exp2_id,
    output logic signed [8:0] exp1_score,
    output logic signed [8:0] exp2_score,
    output logic        hit1,
    output logic [1:0]  slot1,
    output logic        hit2,
    output logic [1:0]  slot2,
    output logic [63:0] psum_south_flat
);
    // 1. Sub-key A Top-2 (4 signed 8-bit scores -> a1, a2)
    logic signed [7:0] sa0, sa1, sa2, sa3, a01_mx, a01_mn, a23_mx, a23_mn, a1_v, a2_v, ca_a, ca_b;
    logic [1:0]        a01_mxi, a01_mni, a23_mxi, a23_mni, a1_i, a2_i, ca_ai, ca_bi;
    assign sa0 = $signed(sa_flat[7:0]);   assign sa1 = $signed(sa_flat[15:8]);
    assign sa2 = $signed(sa_flat[23:16]); assign sa3 = $signed(sa_flat[31:24]);
    assign a01_mx  = (sa0 >= sa1) ? sa0 : sa1; assign a01_mxi = (sa0 >= sa1) ? 2'd0 : 2'd1;
    assign a01_mn  = (sa0 >= sa1) ? sa1 : sa0; assign a01_mni = (sa0 >= sa1) ? 2'd1 : 2'd0;
    assign a23_mx  = (sa2 >= sa3) ? sa2 : sa3; assign a23_mxi = (sa2 >= sa3) ? 2'd2 : 2'd3;
    assign a23_mn  = (sa2 >= sa3) ? sa3 : sa2; assign a23_mni = (sa2 >= sa3) ? 2'd3 : 2'd2;
    assign a1_v    = (a01_mx >= a23_mx) ? a01_mx : a23_mx;
    assign a1_i    = (a01_mx >= a23_mx) ? a01_mxi : a23_mxi;
    assign ca_a    = (a01_mx >= a23_mx) ? a23_mx : a01_mx;
    assign ca_ai   = (a01_mx >= a23_mx) ? a23_mxi : a01_mxi;
    assign ca_b    = (a01_mx >= a23_mx) ? a01_mn : a23_mn;
    assign ca_bi   = (a01_mx >= a23_mx) ? a01_mni : a23_mni;
    assign a2_v    = (ca_a >= ca_b) ? ca_a : ca_b;
    assign a2_i    = (ca_a >= ca_b) ? ca_ai : ca_bi;

    // 2. Sub-key B Top-2 (4 signed 8-bit scores -> b1, b2)
    logic signed [7:0] sb0, sb1, sb2, sb3, b01_mx, b01_mn, b23_mx, b23_mn, b1_v, b2_v, cb_a, cb_b;
    logic [1:0]        b01_mxi, b01_mni, b23_mxi, b23_mni, b1_i, b2_i, cb_ai, cb_bi;
    assign sb0 = $signed(sb_flat[7:0]);   assign sb1 = $signed(sb_flat[15:8]);
    assign sb2 = $signed(sb_flat[23:16]); assign sb3 = $signed(sb_flat[31:24]);
    assign b01_mx  = (sb0 >= sb1) ? sb0 : sb1; assign b01_mxi = (sb0 >= sb1) ? 2'd0 : 2'd1;
    assign b01_mn  = (sb0 >= sb1) ? sb1 : sb0; assign b01_mni = (sb0 >= sb1) ? 2'd1 : 2'd0;
    assign b23_mx  = (sb2 >= sb3) ? sb2 : sb3; assign b23_mxi = (sb2 >= sb3) ? 2'd2 : 2'd3;
    assign b23_mn  = (sb2 >= sb3) ? sb3 : sb2; assign b23_mni = (sb2 >= sb3) ? 2'd3 : 2'd2;
    assign b1_v    = (b01_mx >= b23_mx) ? b01_mx : b23_mx;
    assign b1_i    = (b01_mx >= b23_mx) ? b01_mxi : b23_mxi;
    assign cb_a    = (b01_mx >= b23_mx) ? b23_mx : b01_mx;
    assign cb_ai   = (b01_mx >= b23_mx) ? b23_mxi : b01_mxi;
    assign cb_b    = (b01_mx >= b23_mx) ? b01_mn : b23_mn;
    assign cb_bi   = (b01_mx >= b23_mx) ? b01_mni : b23_mni;
    assign b2_v    = (cb_a >= cb_b) ? cb_a : cb_b;
    assign b2_i    = (cb_a >= cb_b) ? cb_ai : cb_bi;

    // 2.5. Stage-1 -> Stage-2 40-FF Pipeline Register (cuts Sky130 LTP 53 -> 33, -37.7% critical path!)
    logic signed [7:0] a1_vq, a2_vq, b1_vq, b2_vq;
    logic [1:0]        a1_iq, a2_iq, b1_iq, b2_iq;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            a1_vq <= 8'sd0; a2_vq <= 8'sd0; b1_vq <= 8'sd0; b2_vq <= 8'sd0;
            a1_iq <= 2'd0;  a2_iq <= 2'd0;  b1_iq <= 2'd0;  b2_iq <= 2'd0;
        end else begin
            a1_vq <= a1_v;  a2_vq <= a2_v;  b1_vq <= b1_v;  b2_vq <= b2_v;
            a1_iq <= a1_i;  a2_iq <= a2_i;  b1_iq <= b1_i;  b2_iq <= b2_i;
        end
    end

    // 3. Stage-2: 2D Cartesian Global Top-1 & Top-2 Merger
    logic signed [8:0] s1_w, c12_w, c21_w, s2_w;
    logic [3:0]        id1_w, id2_w;
    assign s1_w  = {a1_vq[7], a1_vq} + {b1_vq[7], b1_vq};
    assign c12_w = {a1_vq[7], a1_vq} + {b2_vq[7], b2_vq};
    assign c21_w = {a2_vq[7], a2_vq} + {b1_vq[7], b1_vq};
    assign id1_w = {a1_iq, b1_iq};
    assign id2_w = (c12_w >= c21_w) ? {a1_iq, b2_iq} : {a2_iq, b1_iq};
    assign s2_w  = (c12_w >= c21_w) ? c12_w : c21_w;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            exp1_id    <= 4'd0;
            exp2_id    <= 4'd0;
            exp1_score <= 9'sd0;
            exp2_score <= 9'sd0;
        end else begin
            exp1_id    <= id1_w;
            exp2_id    <= id2_w;
            exp1_score <= s1_w;
            exp2_score <= s2_w;
        end
    end

    // 4. Dual 4-Entry Hardware Hot-Expert Tag CAM
    logic [3:0] m1_vec, m2_vec;
    genvar k;
    generate
        for (k = 0; k < 4; k = k + 1) begin : g_cam
            assign m1_vec[k] = cam_valid[k] && (exp1_id == cam_tags_flat[k*4 +: 4]);
            assign m2_vec[k] = cam_valid[k] && (exp2_id == cam_tags_flat[k*4 +: 4]);
        end
    endgenerate
    assign hit1  = |m1_vec;
    assign slot1 = {m1_vec[2] | m1_vec[3], m1_vec[1] | m1_vec[3]};
    assign hit2  = |m2_vec;
    assign slot2 = {m2_vec[2] | m2_vec[3], m2_vec[1] | m2_vec[3]};

    // 5. 4x4 Zero-Multiplier 1.58-Bit Ternary CIM Micro-Expert Compute Tile
    logic [1:0]  w_reg   [0:15];
    logic [7:0]  act_reg [0:15];
    logic [15:0] psm_reg [0:15];
    genvar r, c;
    generate
        for (r = 0; r < 4; r = r + 1) begin : g_r
            for (c = 0; c < 4; c = c + 1) begin : g_c
                localparam int IDX = r * 4 + c;
                logic [7:0]  a_in;
                logic [15:0] p_in, ext_a, term16;
                logic        w_en, w_neg, sub_cin;
                if (c == 0) begin : g_a0
                    assign a_in = act_west_flat[r*8 +: 8];
                end else begin : g_ac
                    assign a_in = act_reg[r*4 + (c - 1)];
                end
                if (r == 0) begin : g_p0
                    assign p_in = 16'd0;
                end else begin : g_pr
                    assign p_in = psm_reg[(r - 1)*4 + c];
                end
                assign w_en    = w_reg[IDX][0];
                assign w_neg   = w_reg[IDX][1];
                assign sub_cin = w_en & w_neg;
                assign ext_a   = {{8{a_in[7]}}, a_in};
                assign term16  = !w_en ? 16'd0 : (w_neg ? ~ext_a : ext_a);
                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        w_reg[IDX]   <= 2'd0;
                        act_reg[IDX] <= 8'd0;
                        psm_reg[IDX] <= 16'd0;
                    end else begin
                        if (load_w) w_reg[IDX] <= w_trit_flat[IDX*2 +: 2];
                        act_reg[IDX] <= a_in;
                        psm_reg[IDX] <= p_in + term16 + {15'd0, sub_cin};
                    end
                end
            end
        end
        for (c = 0; c < 4; c = c + 1) begin : g_out
            assign psum_south_flat[c*16 +: 16] = psm_reg[12 + c];
        end
    endgenerate
endmodule
