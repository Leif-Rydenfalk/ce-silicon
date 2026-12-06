`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: Zero-Multiplier 4x4 2D Heat & Acoustic Wave PDE Mesh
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

                assign avg8      = 8'(({2'b0, un} + {2'b0, us} + {2'b0, uw} + {2'b0, ue}) >> 2);
                assign half_vel8 = 8'(($signed({1'b0, cur_grid[IDX]}) - $signed({1'b0, prev_grid[IDX]})) >>> 1);
                assign wave8     = avg8 + half_vel8;
                assign next_u    = load_en ? u_init_flat[IDX*8 +: 8] : (mode_wave ? wave8 : avg8);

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
