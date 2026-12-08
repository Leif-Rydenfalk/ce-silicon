`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: SiCore-SparseRouter
// Hardware 4-Way Product-Key Top-1 Micro-Expert Router + 4x4 Zero-Multiplier 1.58-Bit Ternary CIM Tile
module sicore_sparse_router (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        load_w,
    input  logic [31:0] rscore_flat,
    input  logic [31:0] w_trit_flat,
    input  logic [31:0] act_west_flat,
    output logic [1:0]  top1_id,
    output logic [7:0]  top1_score,
    output logic [63:0] psum_south_flat
);
    // 1. Hardware 1-Cycle Product-Key Signed ArgMax Tree
    logic signed [7:0] s0, s1, s2, s3, m01_v, m23_v, win_v;
    logic [1:0]        m01_i, m23_i, win_i;

    assign s0    = $signed(rscore_flat[7:0]);
    assign s1    = $signed(rscore_flat[15:8]);
    assign s2    = $signed(rscore_flat[23:16]);
    assign s3    = $signed(rscore_flat[31:24]);
    assign m01_v = (s0 >= s1) ? s0 : s1;
    assign m01_i = (s0 >= s1) ? 2'd0 : 2'd1;
    assign m23_v = (s2 >= s3) ? s2 : s3;
    assign m23_i = (s2 >= s3) ? 2'd2 : 2'd3;
    assign win_v = (m01_v >= m23_v) ? m01_v : m23_v;
    assign win_i = (m01_v >= m23_v) ? m01_i : m23_i;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            top1_id    <= 2'd0;
            top1_score <= 8'd0;
        end else begin
            top1_id    <= win_i;
            top1_score <= win_v;
        end
    end

    // 2. 4x4 Zero-Multiplier 1.58-Bit Ternary CIM Micro-Expert Array (32 ops/cycle)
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
                logic        w_en, w_neg;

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

                assign w_en   = w_reg[IDX][0];
                assign w_neg  = w_reg[IDX][1];
                assign ext_a  = {{8{a_in[7]}}, a_in};
                assign term16 = !w_en ? 16'd0 : (w_neg ? (~ext_a + 16'd1) : ext_a);

                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        w_reg[IDX]   <= 2'd0;
                        act_reg[IDX] <= 8'd0;
                        psm_reg[IDX] <= 16'd0;
                    end else begin
                        if (load_w) w_reg[IDX] <= w_trit_flat[IDX*2 +: 2];
                        act_reg[IDX] <= a_in;
                        psm_reg[IDX] <= p_in + term16;
                    end
                end
            end
        end
        for (c = 0; c < 4; c = c + 1) begin : g_out
            assign psum_south_flat[c*16 +: 16] = psm_reg[12 + c];
        end
    endgenerate
endmodule
