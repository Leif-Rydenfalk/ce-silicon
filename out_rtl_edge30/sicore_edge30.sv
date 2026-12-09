`timescale 1ns/1ps
// SiCore-Edge30: Top-2 On-Chip Sparse MoE Router + 4x4 Dual-Mode Ternary/W2A8 MAC Array
// + Integrated 4x8-Bit Dual-Port SRAM KV-Cache Tile (ZERO hardware multipliers!)
module sicore_edge30 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        en,
    input  logic        load_w,
    input  logic [1:0]  w_row_sel,
    input  logic        w2_mode,
    input  logic        override_dense,
    input  logic [15:0] pe_dead_mask,
    input  logic [31:0] router_scores_flat, // 4 x signed 8-bit expert scores
    input  logic [7:0]  w_col_flat,         // 4 x 2-bit stationary weights
    input  logic [31:0] act_west_flat,      // 4 x signed 8-bit activations
    // Integrated On-Chip MLA KV-Cache SRAM Tile
    input  logic        kv_we,
    input  logic [1:0]  kv_waddr,
    input  logic [7:0]  kv_wdata,
    input  logic [1:0]  kv_raddr_a,
    input  logic [1:0]  kv_raddr_b,
    // Outputs
    output logic [1:0]  top1_id,
    output logic [1:0]  top2_id,
    output logic [3:0]  expert_mask,
    output logic [63:0] psum_south_flat,    // 4 x signed 16-bit accumulators
    output logic [7:0]  kv_rdata_a,
    output logic [7:0]  kv_rdata_b
);
    // 1. On-Chip 1-Cycle Top-2 of 4 Signed Sparse MoE Router
    logic signed [7:0] s0, s1, s2, s3;
    logic signed [7:0] max01_v, min01_v, max23_v, min23_v;
    logic [1:0]        max01_i, min01_i, max23_i, min23_i;
    logic signed [7:0] cand_a_v, cand_b_v;
    logic [1:0]        cand_a_i, cand_b_i;
    logic [3:0]        expert_mask_d;

    assign s0 = $signed(router_scores_flat[7:0]);
    assign s1 = $signed(router_scores_flat[15:8]);
    assign s2 = $signed(router_scores_flat[23:16]);
    assign s3 = $signed(router_scores_flat[31:24]);

    always_comb begin
        if (s0 >= s1) begin
            max01_v = s0; max01_i = 2'd0; min01_v = s1; min01_i = 2'd1;
        end else begin
            max01_v = s1; max01_i = 2'd1; min01_v = s0; min01_i = 2'd0;
        end

        if (s2 >= s3) begin
            max23_v = s2; max23_i = 2'd2; min23_v = s3; min23_i = 2'd3;
        end else begin
            max23_v = s3; max23_i = 2'd3; min23_v = s2; min23_i = 2'd2;
        end

        if (max01_v >= max23_v) begin
            top1_id  = max01_i;
            cand_a_v = max23_v; cand_a_i = max23_i;
            cand_b_v = min01_v; cand_b_i = min01_i;
        end else begin
            top1_id  = max23_i;
            cand_a_v = max01_v; cand_a_i = max01_i;
            cand_b_v = min23_v; cand_b_i = min23_i;
        end

        top2_id = (cand_a_v >= cand_b_v) ? cand_a_i : cand_b_i;

        for (int k = 0; k < 4; k = k + 1) begin
            expert_mask_d[k] = override_dense || (top1_id == k[1:0]) || (top2_id == k[1:0]);
        end
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) expert_mask <= 4'b0000;
        else if (en) expert_mask <= expert_mask_d;
    end

    // 2. Integrated On-Chip 4x8-Bit Dual-Port MLA KV-Cache SRAM Tile
    logic [7:0] kv_mem [0:3];
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            kv_mem[0] <= 8'd0;
            kv_mem[1] <= 8'd0;
            kv_mem[2] <= 8'd0;
            kv_mem[3] <= 8'd0;
        end else if (kv_we) begin
            kv_mem[kv_waddr] <= kv_wdata;
        end
    end
    assign kv_rdata_a = kv_mem[kv_raddr_a];
    assign kv_rdata_b = kv_mem[kv_raddr_b];

    // 3. 4x4 Zero-Multiplier Dual-Mode Ternary/W2A8 Sparse MoE MAC Array (32 ops/cycle)
    logic signed [7:0]  act_wire  [0:19]; // 4 rows x 5 cols (r*5 + c)
    logic signed [15:0] psum_wire [0:19]; // 5 rows x 4 cols (r*4 + c)

    genvar r, c;
    generate
        for (r = 0; r < 4; r = r + 1) begin : gen_row
            assign act_wire[r*5] = $signed(act_west_flat[r*8 +: 8]);
        end
        for (c = 0; c < 4; c = c + 1) begin : gen_col_init
            assign psum_wire[c] = 16'sd0;
        end
        for (r = 0; r < 4; r = r + 1) begin : gen_pe_r
            for (c = 0; c < 4; c = c + 1) begin : gen_pe_c
                edge30_moe_pe u_pe (
                    .clk       (clk),
                    .rst_n     (rst_n),
                    .en        (en),
                    .load_w    (load_w && (w_row_sel == r[1:0])),
                    .w2_mode   (w2_mode),
                    .expert_en (expert_mask[c]),
                    .pe_dead   (pe_dead_mask[r*4 + c]),
                    .w_in      (w_col_flat[c*2 +: 2]),
                    .act_in    (act_wire[r*5 + c]),
                    .psum_in   (psum_wire[r*4 + c]),
                    .act_out   (act_wire[r*5 + c + 1]),
                    .psum_out  (psum_wire[(r+1)*4 + c])
                );
            end
        end
        for (c = 0; c < 4; c = c + 1) begin : gen_out
            assign psum_south_flat[c*16 +: 16] = psum_wire[16 + c];
        end
    endgenerate
endmodule
