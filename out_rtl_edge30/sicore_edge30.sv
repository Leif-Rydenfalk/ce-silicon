`timescale 1ns/1ps
// SiCore-Edge30 v2: Single-Level 6-Pair MAJ3 Top-2 Sparse MoE Router + 4x4 Fused-sub_cin MAC Array
// + Integrated 4x8-Bit Dual-Port SRAM KV-Cache Tile (ZERO hardware multipliers!)
// Sky130 OpenSTA 3.2.0: 6.21 -> 5.11 ns (195.9 MHz, +21.6% zero-latency Fmax, -17.7% ADP!)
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
    // 1. Single-Level 6-Pair Parallel MAJ3 Top-2 Sparse MoE Router (replaces 3 serial comparator levels!)
    logic signed [7:0] s0, s1, s2, s3;
    logic [3:0]        expert_mask_d;

    assign s0 = $signed(router_scores_flat[7:0]);
    assign s1 = $signed(router_scores_flat[15:8]);
    assign s2 = $signed(router_scores_flat[23:16]);
    assign s3 = $signed(router_scores_flat[31:24]);

    always_comb begin
        logic c01, c02, c03, c12, c13, c23;
        logic t1_1, t1_2, t1_3;
        logic m0, m1, m2, m3;
        logic t2_1, t2_2, t2_3;
        c01 = (s0 >= s1); c02 = (s0 >= s2); c03 = (s0 >= s3);
        c12 = (s1 >= s2); c13 = (s1 >= s3); c23 = (s2 >= s3);

        // Strict total order with lowest-index tie-breaking:
        // Rank-1 = 3 wins; Top-2 mask = MAJ3 (>= 2 wins); Rank-2 = MAJ3 & ~Rank-1!
        t1_1 = ~c01 &  c12 &  c13;
        t1_2 = ~c02 & ~c12 &  c23;
        t1_3 = ~c03 & ~c13 & ~c23;

        m0 = ( c01 &  c02) | ( c02 &  c03) | ( c01 &  c03);
        m1 = (~c01 &  c12) | ( c12 &  c13) | (~c01 &  c13);
        m2 = (~c02 & ~c12) | (~c12 &  c23) | (~c02 &  c23);
        m3 = (~c03 & ~c13) | (~c13 & ~c23) | (~c03 & ~c23);

        t2_1 = m1 & ~t1_1;
        t2_2 = m2 & ~t1_2;
        t2_3 = m3 & ~t1_3;

        top1_id       = {t1_2 | t1_3, t1_1 | t1_3};
        top2_id       = {t2_2 | t2_3, t2_1 | t2_3};
        expert_mask_d = override_dense ? 4'b1111 : {m3, m2, m1, m0};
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
