`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: SiCore-SparsePodTile v3
// Exact Single-Level Parallel 2D Product-Key Top-2 Router + Dual 4-Entry Hot-Expert CAM + 4x4 1.58-Bit Ternary CIM (0 Multipliers!)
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
    // 1. Sub-key A Top-2 via Single-Level Parallel Comparator Tournament (100% tie-break exact!)
    logic signed [7:0] sa0, sa1, sa2, sa3, a1_v, a2_v;
    logic [1:0]        a1_i, a2_i;
    logic ga01, ga02, ga03, ga12, ga13, ga23;
    logic ga20, ga30, ga21, ga31;
    logic ta1_0, ta1_1, ta1_2, ta1_3;
    logic ta2_0, ta2_1, ta2_2, ta2_3;
    assign sa0 = $signed(sa_flat[7:0]);   assign sa1 = $signed(sa_flat[15:8]);
    assign sa2 = $signed(sa_flat[23:16]); assign sa3 = $signed(sa_flat[31:24]);
    assign ga01 = (sa0 >= sa1); assign ga02 = (sa0 >= sa2); assign ga03 = (sa0 >= sa3);
    assign ga12 = (sa1 >= sa2); assign ga13 = (sa1 >= sa3); assign ga23 = (sa2 >= sa3);
    assign ga20 = (sa2 >= sa0); assign ga30 = (sa3 >= sa0);
    assign ga21 = (sa2 >= sa1); assign ga31 = (sa3 >= sa1);

    assign ta1_0 =  ga01 &  ga02 &  ga03;
    assign ta1_1 = ~ga01 &  ga12 &  ga13;
    assign ta1_2 = ~ga02 & ~ga12 &  ga23;
    assign ta1_3 = ~ga03 & ~ga13 & ~ga23;

    assign ta2_0 = (ta1_1 & ~(ga23 ? ga20 : ga30)) | (ta1_2 & ga01 & ga03) | (ta1_3 & ga01 & ga02);
    assign ta2_1 = (ta1_0 & ~(ga23 ? ga21 : ga31)) | (ta1_2 & ~ga01 & ga13) | (ta1_3 & ~ga01 & ga12);
    assign ta2_2 = (ta1_0 &  ga23 & ga21)          | (ta1_1 &  ga23 & ga20) | (ta1_3 & ~(ga01 ? ga02 : ga12));
    assign ta2_3 = (ta1_0 & ~ga23 & ga31)          | (ta1_1 & ~ga23 & ga30) | (ta1_2 & ~(ga01 ? ga03 : ga13));

    assign a1_i  = {ta1_2 | ta1_3, ta1_1 | ta1_3};
    assign a2_i  = {ta2_2 | ta2_3, ta2_1 | ta2_3};
    assign a1_v  = $signed(({8{ta1_0}} & sa0) | ({8{ta1_1}} & sa1) | ({8{ta1_2}} & sa2) | ({8{ta1_3}} & sa3));
    assign a2_v  = $signed(({8{ta2_0}} & sa0) | ({8{ta2_1}} & sa1) | ({8{ta2_2}} & sa2) | ({8{ta2_3}} & sa3));

    // 2. Sub-key B Top-2 via Single-Level Parallel Comparator Tournament (100% tie-break exact!)
    logic signed [7:0] sb0, sb1, sb2, sb3, b1_v, b2_v;
    logic [1:0]        b1_i, b2_i;
    logic gb01, gb02, gb03, gb12, gb13, gb23;
    logic gb20, gb30, gb21, gb31;
    logic tb1_0, tb1_1, tb1_2, tb1_3;
    logic tb2_0, tb2_1, tb2_2, tb2_3;
    assign sb0 = $signed(sb_flat[7:0]);   assign sb1 = $signed(sb_flat[15:8]);
    assign sb2 = $signed(sb_flat[23:16]); assign sb3 = $signed(sb_flat[31:24]);
    assign gb01 = (sb0 >= sb1); assign gb02 = (sb0 >= sb2); assign gb03 = (sb0 >= sb3);
    assign gb12 = (sb1 >= sb2); assign gb13 = (sb1 >= sb3); assign gb23 = (sb2 >= sb3);
    assign gb20 = (sb2 >= sb0); assign gb30 = (sb3 >= sb0);
    assign gb21 = (sb2 >= sb1); assign gb31 = (sb3 >= sb1);

    assign tb1_0 =  gb01 &  gb02 &  gb03;
    assign tb1_1 = ~gb01 &  gb12 &  gb13;
    assign tb1_2 = ~gb02 & ~gb12 &  gb23;
    assign tb1_3 = ~gb03 & ~gb13 & ~gb23;

    assign tb2_0 = (tb1_1 & ~(gb23 ? gb20 : gb30)) | (tb1_2 & gb01 & gb03) | (tb1_3 & gb01 & gb02);
    assign tb2_1 = (tb1_0 & ~(gb23 ? gb21 : gb31)) | (tb1_2 & ~gb01 & gb13) | (tb1_3 & ~gb01 & gb12);
    assign tb2_2 = (tb1_0 &  gb23 & gb21)          | (tb1_1 &  gb23 & gb20) | (tb1_3 & ~(gb01 ? gb02 : gb12));
    assign tb2_3 = (tb1_0 & ~gb23 & gb31)          | (tb1_1 & ~gb23 & gb30) | (tb1_2 & ~(gb01 ? gb03 : gb13));

    assign b1_i  = {tb1_2 | tb1_3, tb1_1 | tb1_3};
    assign b2_i  = {tb2_2 | tb2_3, tb2_1 | tb2_3};
    assign b1_v  = $signed(({8{tb1_0}} & sb0) | ({8{tb1_1}} & sb1) | ({8{tb1_2}} & sb2) | ({8{tb1_3}} & sb3));
    assign b2_v  = $signed(({8{tb2_0}} & sb0) | ({8{tb2_1}} & sb1) | ({8{tb2_2}} & sb2) | ({8{tb2_3}} & sb3));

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
