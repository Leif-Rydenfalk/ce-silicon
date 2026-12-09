// SiCore-ZeroMulNormBlock v2: 2-Stage Pipelined Pre-Norm (L1ShiftNorm4) ->
// Single-Adder Fused sub_cin Top-2 Sparse MoE W2A8 FFN -> Residual Skip ->
// 2-Stage Pipelined Post-Norm (L1ShiftNorm4) (0 multipliers, 0 dividers, 0 sqrt, 0 DSP48E2!)
module sicore_zeromul_norm_block (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [31:0] x_in_flat,
    input  logic        load_w,
    input  logic [1:0]  w_row_sel,
    input  logic        w2_mode,
    input  logic        override_dense,
    input  logic        do_relu,
    input  logic [31:0] moe_scores_flat,
    input  logic [7:0]  w_in_col_flat,
    output logic [9:0]  l1_in_q,
    output logic [31:0] xn_flat,
    output logic [3:0]  expert_mask_q,
    output logic [31:0] y_res_flat,
    output logic [9:0]  l1_out_q,
    output logic [31:0] y_norm_flat
);
    // Stage 0A / 0B: 2-Stage Pipelined Zero-Mul L1ShiftNorm4 Pre-Norm
    logic [9:0]  pre_l1_c, pre_oh_c, pre_oh_q;
    logic [8:0]  pre_qtr_oh_c, pre_qtr_oh_q;
    logic [31:0] pre_x_q, pre_y_c;
    logic [31:0] xn_r, x_d1;

    l1_shift_norm4_s1 u_prenorm_s1 (
        .x_flat (x_in_flat),
        .l1_sum (pre_l1_c),
        .oh     (pre_oh_c),
        .qtr_oh (pre_qtr_oh_c)
    );
    l1_shift_norm4_s2 u_prenorm_s2 (
        .x_flat (pre_x_q),
        .oh     (pre_oh_q),
        .qtr_oh (pre_qtr_oh_q),
        .y_flat (pre_y_c)
    );

    // Top-2 Sparse MoE Router
    logic [3:0] mask_c;
    always_comb begin
        logic signed [7:0] s0, s1, s2, s3;
        logic [1:0] w01, l01, w23, l23, top1, top2;
        s0 = moe_scores_flat[7:0];   s1 = moe_scores_flat[15:8];
        s2 = moe_scores_flat[23:16]; s3 = moe_scores_flat[31:24];
        if (s0 >= s1) begin w01 = 2'd0; l01 = 2'd1; end else begin w01 = 2'd1; l01 = 2'd0; end
        if (s2 >= s3) begin w23 = 2'd2; l23 = 2'd3; end else begin w23 = 2'd3; l23 = 2'd2; end
        if (((w01==2'd0)?s0:s1) >= ((w23==2'd2)?s2:s3)) begin
            top1 = w01;
            top2 = (((l01==2'd0)?s0:s1) >= ((w23==2'd2)?s2:s3)) ? l01 : w23;
        end else begin
            top1 = w23;
            top2 = (((w01==2'd0)?s0:s1) >= ((l23==2'd2)?s2:s3)) ? w01 : l23;
        end
        mask_c = override_dense ? 4'b1111 : ((4'b0001 << top1) | (4'b0001 << top2));
    end

    // Stage 1: 4x4 Zero-Multiplier W2A8 / 1.58b Systolic FFN (fused single-adder sub_cin PE!)
    logic [1:0]         w_reg [0:3][0:3];
    logic signed [7:0]  act_pipe [0:3][0:3];
    logic signed [15:0] psum_pipe [0:3][0:3];
    logic [31:0]        y_res_r;

    function automatic logic signed [15:0] w2a8_add_operand(
        input logic [1:0]        w2,
        input logic              is_w2,
        input logic              en,
        input logic signed [7:0] a
    );
        logic signed [15:0] a16;
        a16 = {{8{a[7]}}, a};
        if (!en) w2a8_add_operand = 16'sd0;
        else case (w2)
            2'b01:   w2a8_add_operand = a16;
            2'b11:   w2a8_add_operand = ~a16; // +1 fused into carry-in of single 16-bit adder!
            2'b10:   w2a8_add_operand = is_w2 ? (a16 <<< 1) : 16'sd0;
            default: w2a8_add_operand = 16'sd0;
        endcase
    endfunction

    /* verilator lint_off UNUSEDSIGNAL */
    function automatic logic signed [7:0] relu_q8(input logic signed [15:0] acc, input logic relu_en);
        if (relu_en && acc[15]) relu_q8 = 8'sd0;
        else                    relu_q8 = acc[10:3];
    endfunction
    /* verilator lint_on UNUSEDSIGNAL */

    function automatic logic signed [7:0] sat_add8(input logic signed [7:0] a, input logic signed [7:0] b);
        logic signed [8:0] s;
        s = {a[7], a} + {b[7], b};
        if (s > 9'sd127)       sat_add8 = 8'sd127;
        else if (s < -9'sd128) sat_add8 = -8'sd128;
        else                   sat_add8 = s[7:0];
    endfunction

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            l1_in_q       <= 10'd0;
            pre_oh_q      <= 10'd0;
            pre_qtr_oh_q  <= 9'd0;
            pre_x_q       <= 32'd0;
            xn_r          <= 32'd0;
            x_d1          <= 32'd0;
            expert_mask_q <= 4'd0;
            y_res_r       <= 32'd0;
            for (int r = 0; r < 4; r = r + 1)
                for (int c = 0; c < 4; c = c + 1) begin
                    w_reg[r][c]     <= 2'b00;
                    act_pipe[r][c]  <= 8'sd0;
                    psum_pipe[r][c] <= 16'sd0;
                end
        end else begin
            // Stage 0A -> 0B
            l1_in_q       <= pre_l1_c;
            pre_oh_q      <= pre_oh_c;
            pre_qtr_oh_q  <= pre_qtr_oh_c;
            pre_x_q       <= x_in_flat;
            xn_r          <= pre_y_c;
            x_d1          <= pre_x_q;
            expert_mask_q <= mask_c;
            if (load_w) begin
                for (int c = 0; c < 4; c = c + 1)
                    w_reg[w_row_sel][c] <= w_in_col_flat[c*2 +: 2];
            end
            for (int r = 0; r < 4; r = r + 1) begin
                for (int c = 0; c < 4; c = c + 1) begin
                    logic signed [7:0]  ain;
                    logic signed [15:0] pin, op_b;
                    logic               sub_cin;
                    ain     = (c == 0) ? xn_r[r*8 +: 8] : act_pipe[r][c-1];
                    pin     = (r == 0) ? 16'sd0         : psum_pipe[r-1][c];
                    op_b    = w2a8_add_operand(w_reg[r][c], w2_mode, expert_mask_q[c], ain);
                    sub_cin = expert_mask_q[c] && (w_reg[r][c] == 2'b11);
                    act_pipe[r][c]  <= ain;
                    psum_pipe[r][c] <= pin + op_b + {15'd0, sub_cin};
                end
            end
            for (int c = 0; c < 4; c = c + 1) begin
                logic signed [7:0] fq, xr;
                fq = relu_q8(psum_pipe[3][c], do_relu);
                xr = x_d1[c*8 +: 8];
                y_res_r[c*8 +: 8] <= sat_add8(xr, fq);
            end
        end
    end

    // Stage 2A / 2B: 2-Stage Pipelined Post-Residual Zero-Mul L1ShiftNorm4
    logic [9:0]  post_l1_c, post_oh_c, post_oh_q;
    logic [8:0]  post_qtr_oh_c, post_qtr_oh_q;
    logic [31:0] post_x_q, post_y_c;

    l1_shift_norm4_s1 u_postnorm_s1 (
        .x_flat (y_res_r),
        .l1_sum (post_l1_c),
        .oh     (post_oh_c),
        .qtr_oh (post_qtr_oh_c)
    );
    l1_shift_norm4_s2 u_postnorm_s2 (
        .x_flat (post_x_q),
        .oh     (post_oh_q),
        .qtr_oh (post_qtr_oh_q),
        .y_flat (post_y_c)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            l1_out_q      <= 10'd0;
            post_oh_q     <= 10'd0;
            post_qtr_oh_q <= 9'd0;
            post_x_q      <= 32'd0;
            y_norm_flat   <= 32'd0;
        end else begin
            l1_out_q      <= post_l1_c;
            post_oh_q     <= post_oh_c;
            post_qtr_oh_q <= post_qtr_oh_c;
            post_x_q      <= y_res_r;
            y_norm_flat   <= post_y_c;
        end
    end

    assign xn_flat    = xn_r;
    assign y_res_flat = y_res_r;
endmodule
