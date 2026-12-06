`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: SiCore-Omega3D
// 4-Tier 3D Fused 8-Wide XNOR-Popcount (512 ops/cyc) + 256-Way Parallel On-Chip Sign-Muon Training (0 Multipliers!)
module sicore_omega3d (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         load_w,
    input  logic         bwd_mode,
    input  logic         update_en,
    input  logic [7:0]   dy_nz,
    input  logic [7:0]   dy_neg,
    input  logic [511:0] w_master_in_flat,
    input  logic [31:0]  act_west_flat,
    input  logic [31:0]  dy_west_flat,
    output logic [63:0]  psum_south_flat,
    output logic [255:0] w_sign_flat
);
    logic [15:0] mw_reg  [0:31];
    logic [7:0]  act_reg [0:31];
    logic [7:0]  dy_reg  [0:31];
    logic [7:0]  psm_reg [0:31];

    genvar z, lc, r, b;
    generate
        for (z = 0; z < 4; z = z + 1) begin : g_tier
            for (lc = 0; lc < 2; lc = lc + 1) begin : g_col
                localparam int C = z * 2 + lc;
                for (r = 0; r < 4; r = r + 1) begin : g_row
                    localparam int IDX = r * 8 + C;
                    logic [7:0]  a_in, d_in, op_vec, w_sign, xnor_v, dot8, p_in;
                    logic [3:0]  pop4;
                    logic [15:0] next_mw;
                    logic        step_valid;

                    if (lc == 0) begin : g_in0
                        assign a_in = act_west_flat[r*8 +: 8];
                        assign d_in = dy_west_flat[r*8 +: 8];
                    end else begin : g_in1
                        assign a_in = act_reg[r*8 + (C - 1)];
                        assign d_in = dy_reg[r*8 + (C - 1)];
                    end
                    if (r == 0) begin : g_p0
                        assign p_in = 8'd0;
                    end else begin : g_pr
                        assign p_in = psm_reg[(r - 1)*8 + C];
                    end

                    assign step_valid = update_en && dy_nz[C];
                    for (b = 0; b < 8; b = b + 1) begin : g_bit
                        logic m0, m1, inc_i, n0, n1, d0, d1;
                        assign m0        = mw_reg[IDX][b*2];
                        assign m1        = mw_reg[IDX][b*2 + 1];
                        assign w_sign[b] = ~m1;
                        assign inc_i     = ~(a_in[b] ^ dy_neg[C]);
                        assign n1        = m1 & ~m0;
                        assign n0        = ~m1 | ~m0;
                        assign d1        = m1 | ~m0;
                        assign d0        = ~m1 & ~m0;
                        assign next_mw[b*2]     = load_w ? w_master_in_flat[IDX*16 + b*2]     : (step_valid ? (inc_i ? n0 : d0) : m0);
                        assign next_mw[b*2 + 1] = load_w ? w_master_in_flat[IDX*16 + b*2 + 1] : (step_valid ? (inc_i ? n1 : d1) : m1);
                    end

                    assign op_vec = bwd_mode ? d_in : a_in;
                    assign xnor_v = ~(w_sign ^ op_vec);
                    assign pop4   = {3'b0, xnor_v[0]} + {3'b0, xnor_v[1]} + {3'b0, xnor_v[2]} + {3'b0, xnor_v[3]}
                                  + {3'b0, xnor_v[4]} + {3'b0, xnor_v[5]} + {3'b0, xnor_v[6]} + {3'b0, xnor_v[7]};
                    assign dot8   = {3'b0, pop4, 1'b0} - 8'd8;

                    always_ff @(posedge clk or negedge rst_n) begin
                        if (!rst_n) begin
                            mw_reg[IDX]  <= 16'd0;
                            act_reg[IDX] <= 8'd0;
                            dy_reg[IDX]  <= 8'd0;
                            psm_reg[IDX] <= 8'd0;
                        end else begin
                            mw_reg[IDX]  <= next_mw;
                            act_reg[IDX] <= a_in;
                            dy_reg[IDX]  <= d_in;
                            psm_reg[IDX] <= p_in + dot8;
                        end
                    end

                    assign w_sign_flat[IDX*8 +: 8] = w_sign;
                end
                assign psum_south_flat[C*8 +: 8] = psm_reg[24 + C];
            end
        end
    endgenerate
endmodule
