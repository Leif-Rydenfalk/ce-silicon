`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: Zero-Multiplier 4x4 2D Heat & Acoustic Wave PDE Mesh (v2: 4:2 CSA + Prefix CSel)
module sicore_simgrid_4x4 (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         step_en,
    input  logic         load_en,
    input  logic         mode_wave,
    input  logic [7:0]   boundary_val,
    input  logic [127:0] u_init_flat,
    output logic [127:0] u_cur_flat
);
    logic [7:0] cur_grid  [0:15];
    logic [7:0] prev_grid [0:15];

    genvar r, c;
    generate
        for (r = 0; r < 4; r = r + 1) begin : gen_r
            for (c = 0; c < 4; c = c + 1) begin : gen_c
                localparam int IDX = r * 4 + c;
                logic [7:0] un, us, uw, ue, avg8, half_vel8, wave8, next_u;

                // 4:2 CSA (bits [9:1] only; bit 0 discarded by >> 2) + 1-gate c2 + 4+4 Prefix Carry-Select
                logic [8:0] s1;
                logic [8:1] c1;
                logic [9:1] s2, c2;
                logic [4:0] a_m0, a_m1;
                logic [3:0] a_h0, a_h1;
                logic       a_c2, a_c6;

                // 1-gate bit-0 carry + 3+5 CSel signed diff for (cur - prev) >>> 1
                logic       v_c1;
                logic [3:0] v_lo;
                logic [4:0] v_h0, v_h1;

                // 4+4 CSel 8-bit add for avg8 + half_vel8
                logic [4:0] w_lo;
                logic [3:0] w_h0, w_h1;

                if (r == 0) begin : g_n_bnd
                    assign un = boundary_val;
                end else begin : g_n_int
                    assign un = cur_grid[(r - 1) * 4 + c];
                end
                if (r == 3) begin : g_s_bnd
                    assign us = boundary_val;
                end else begin : g_s_int
                    assign us = cur_grid[(r + 1) * 4 + c];
                end
                if (c == 0) begin : g_w_bnd
                    assign uw = boundary_val;
                end else begin : g_w_int
                    assign uw = cur_grid[r * 4 + (c - 1)];
                end
                if (c == 3) begin : g_e_bnd
                    assign ue = boundary_val;
                end else begin : g_e_int
                    assign ue = cur_grid[r * 4 + (c + 1)];
                end

                assign s1   = {1'b0, un ^ us ^ uw};
                assign c1   = (un & us) | (us & uw) | (un & uw);
                assign s2   = {1'b0, s1[8:1]} ^ {1'b0, c1} ^ {2'b0, ue[7:1]};
                assign c2   = {((s1[8:1] & c1) | (c1 & {1'b0, ue[7:1]}) | (s1[8:1] & {1'b0, ue[7:1]})), (s1[0] & ue[0])};
                // Since c2[0] == 1'b0, carry out of bit 1 of (s2 + c2) is strictly s2[1] & c2[1]
                assign a_c2 = s2[1] & c2[1];
                assign a_m0 = {1'b0, s2[5:2]} + {1'b0, c2[5:2]};
                assign a_m1 = {1'b0, s2[5:2]} + {1'b0, c2[5:2]} + 5'd1;
                assign a_c6 = a_m0[4] | (a_c2 & a_m1[4]);
                assign a_h0 = s2[9:6] + c2[9:6];
                assign a_h1 = s2[9:6] + c2[9:6] + 4'd1;
                assign avg8 = {(a_c6 ? a_h1 : a_h0), (a_c2 ? a_m1[3:0] : a_m0[3:0])};

                // Carry out of bit 0 of (cur[0] + ~prev[0] + 1) is cur[0] | ~prev[0]
                assign v_c1      = cur_grid[IDX][0] | ~prev_grid[IDX][0];
                assign v_lo      = {1'b0, cur_grid[IDX][3:1]} + {1'b0, ~prev_grid[IDX][3:1]} + {3'b0, v_c1};
                assign v_h0      = {1'b0, cur_grid[IDX][7:4]} + {1'b1, ~prev_grid[IDX][7:4]};
                assign v_h1      = {1'b0, cur_grid[IDX][7:4]} + {1'b1, ~prev_grid[IDX][7:4]} + 5'd1;
                assign half_vel8 = {(v_lo[3] ? v_h1 : v_h0), v_lo[2:0]};

                assign w_lo  = {1'b0, avg8[3:0]} + {1'b0, half_vel8[3:0]};
                assign w_h0  = avg8[7:4] + half_vel8[7:4];
                assign w_h1  = avg8[7:4] + half_vel8[7:4] + 4'd1;
                assign wave8 = {(w_lo[4] ? w_h1 : w_h0), w_lo[3:0]};

                assign next_u = load_en ? u_init_flat[IDX*8 +: 8] : (mode_wave ? wave8 : avg8);

                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        cur_grid[IDX]  <= 8'd0;
                        prev_grid[IDX] <= 8'd0;
                    end else if (step_en) begin
                        cur_grid[IDX]  <= next_u;
                        prev_grid[IDX] <= load_en ? u_init_flat[IDX*8 +: 8] : cur_grid[IDX];
                    end
                end
                assign u_cur_flat[IDX*8 +: 8] = cur_grid[IDX];
            end
        end
    endgenerate
endmodule
