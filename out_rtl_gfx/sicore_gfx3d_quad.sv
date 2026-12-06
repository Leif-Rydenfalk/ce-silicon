`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: SiCore-Gfx3D 4-Lane Fragment Shader + Z-Buffer + 2x RT-Core
module sicore_gfx3d_quad (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [3:0]  inside_tri,
    input  logic [31:0] z_in_flat,
    input  logic [31:0] base_col_flat,
    input  logic signed [3:0] light_w4,
    input  logic [7:0]  ambient,
    input  logic [15:0] ray_tx_min_flat,
    input  logic [15:0] ray_tx_max_flat,
    input  logic [15:0] ray_ty_min_flat,
    input  logic [15:0] ray_ty_max_flat,
    output logic [3:0]  z_pass,
    output logic [31:0] pixel_col_flat,
    output logic [31:0] z_stored_flat,
    output logic [1:0]  ray_hit
);
    genvar i;
    generate
        for (i = 0; i < 4; i = i + 1) begin : gen_lane
            logic [7:0] z_reg;
            logic [7:0] col_reg;
            logic [7:0] z_cur;
            logic [7:0] base_c;
            logic signed [8:0] diff_q;
            logic [8:0] sum_c;
            logic [7:0] shaded;
            logic pass_w;

            assign z_cur  = z_in_flat[i*8 +: 8];
            assign base_c = base_col_flat[i*8 +: 8];
            assign pass_w = inside_tri[i] && (z_cur < z_reg);
            assign diff_q = 9'(($signed({{4{base_c[7]}}, base_c}) * $signed({{8{light_w4[3]}}, light_w4})) >>> 3);
            assign sum_c  = (diff_q[8] ? 9'd0 : {1'b0, diff_q[7:0]}) + {1'b0, ambient};
            assign shaded = sum_c[8] ? 8'hFF : sum_c[7:0];

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    z_reg   <= 8'hFF;
                    col_reg <= 8'h00;
                end else if (pass_w) begin
                    z_reg   <= z_cur;
                    col_reg <= shaded;
                end
            end

            assign z_pass[i]               = pass_w;
            assign pixel_col_flat[i*8 +: 8] = col_reg;
            assign z_stored_flat[i*8 +: 8]  = z_reg;
        end

        for (i = 0; i < 2; i = i + 1) begin : gen_rt
            logic [7:0] tx0, tx1, ty0, ty1, t_enter, t_exit;
            assign tx0     = ray_tx_min_flat[i*8 +: 8];
            assign tx1     = ray_tx_max_flat[i*8 +: 8];
            assign ty0     = ray_ty_min_flat[i*8 +: 8];
            assign ty1     = ray_ty_max_flat[i*8 +: 8];
            assign t_enter = (tx0 > ty0) ? tx0 : ty0;
            assign t_exit  = (tx1 < ty1) ? tx1 : ty1;
            assign ray_hit[i] = (t_enter <= t_exit);
        end
    endgenerate
endmodule
