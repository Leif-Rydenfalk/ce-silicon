`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: SiCore-HyperTrain3D
// 4-Tier 3D Bi-Directional Forward (Wx) + Backward (W^T dy) + On-Chip Local Sign-Muon Weight Update (0 Multipliers!)
module sicore_hypertrain3d (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         load_w,
    input  logic         bwd_mode,
    input  logic         update_en,
    input  logic [127:0] w_master_in_flat,
    input  logic [31:0]  act_west_flat,
    input  logic [31:0]  dy_west_flat,
    output logic [127:0] psum_south_flat,
    output logic [127:0] master_w_flat
);
    logic signed [3:0] mw_reg  [0:31];
    logic [7:0]        act_reg [0:31];
    logic [7:0]        dy_reg  [0:31];
    logic [15:0]       psm_reg [0:31];

    genvar z, lc, r;
    generate
        for (z = 0; z < 4; z = z + 1) begin : g_tier
            for (lc = 0; lc < 2; lc = lc + 1) begin : g_col
                localparam int C = z * 2 + lc;
                for (r = 0; r < 4; r = r + 1) begin : g_row
                    localparam int IDX = r * 8 + C;
                    logic [7:0]        a_in, d_in, op_vec;
                    logic [15:0]       p_in, ext_op, term16;
                    logic              is_pos, is_neg, step_valid, inc_dir;
                    logic signed [3:0] next_mw;

                    if (lc == 0) begin : g_in0
                        assign a_in = act_west_flat[r*8 +: 8];
                        assign d_in = dy_west_flat[r*8 +: 8];
                    end else begin : g_in1
                        assign a_in = act_reg[r*8 + (C - 1)];
                        assign d_in = dy_reg[r*8 + (C - 1)];
                    end
                    if (r == 0) begin : g_p0
                        assign p_in = 16'd0;
                    end else begin : g_pr
                        assign p_in = psm_reg[(r - 1)*8 + C];
                    end

                    // Live Hardware STE Ternary Quantizer on 4-bit latent master weight
                    assign is_pos = (mw_reg[IDX] >= 4'sd2);
                    assign is_neg = (mw_reg[IDX] <= -4'sd2);
                    assign op_vec = bwd_mode ? d_in : a_in;
                    assign ext_op = {{8{op_vec[7]}}, op_vec};
                    assign term16 = is_pos ? ext_op : (is_neg ? (~ext_op + 16'd1) : 16'd0);

                    // Local On-Chip Sign-Muon Weight Update (saturating [-7, +7])
                    logic signed [3:0] wm_load_val;
                    assign wm_load_val = $signed(w_master_in_flat[IDX*4 +: 4]);
                    assign step_valid  = update_en && (a_in != 8'd0) && (d_in != 8'd0);
                    assign inc_dir     = a_in[7] ^ d_in[7];
                    always_comb begin
                        if (load_w) begin
                            next_mw = wm_load_val;
                        end else if (step_valid) begin
                            if (inc_dir)
                                next_mw = (mw_reg[IDX] == 4'sd7) ? 4'sd7 : (mw_reg[IDX] + 4'sd1);
                            else
                                next_mw = (mw_reg[IDX] <= -4'sd7) ? -4'sd7 : (mw_reg[IDX] - 4'sd1);
                        end else begin
                            next_mw = mw_reg[IDX];
                        end
                    end

                    always_ff @(posedge clk or negedge rst_n) begin
                        if (!rst_n) begin
                            mw_reg[IDX]  <= 4'sd0;
                            act_reg[IDX] <= 8'd0;
                            dy_reg[IDX]  <= 8'd0;
                            psm_reg[IDX] <= 16'd0;
                        end else begin
                            mw_reg[IDX]  <= next_mw;
                            act_reg[IDX] <= a_in;
                            dy_reg[IDX]  <= d_in;
                            psm_reg[IDX] <= p_in + term16;
                        end
                    end

                    assign master_w_flat[IDX*4 +: 4] = mw_reg[IDX];
                end
                assign psum_south_flat[C*16 +: 16] = psm_reg[24 + C];
            end
        end
    endgenerate
endmodule
