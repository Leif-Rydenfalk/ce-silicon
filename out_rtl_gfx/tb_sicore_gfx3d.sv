`timescale 1ns/1ps
module tb_sicore_gfx3d;
    logic        clk, rst_n;
    logic [3:0]  inside_tri, z_pass;
    logic [31:0] z_in_flat, base_col_flat, pixel_col_flat, z_stored_flat;
    logic signed [3:0] light_w4;
    logic [7:0]  ambient;
    logic [15:0] ray_tx_min_flat, ray_tx_max_flat, ray_ty_min_flat, ray_ty_max_flat;
    logic [1:0]  ray_hit;

    initial begin clk = 1'b0; forever #2 clk = ~clk; end

    sicore_gfx3d_quad dut (
        .clk(clk), .rst_n(rst_n), .inside_tri(inside_tri),
        .z_in_flat(z_in_flat), .base_col_flat(base_col_flat),
        .light_w4(light_w4), .ambient(ambient),
        .ray_tx_min_flat(ray_tx_min_flat), .ray_tx_max_flat(ray_tx_max_flat),
        .ray_ty_min_flat(ray_ty_min_flat), .ray_ty_max_flat(ray_ty_max_flat),
        .z_pass(z_pass), .pixel_col_flat(pixel_col_flat),
        .z_stored_flat(z_stored_flat), .ray_hit(ray_hit)
    );

    initial begin
        rst_n = 1'b0; inside_tri = 4'b0; z_in_flat = 32'hFFFFFFFF;
        base_col_flat = 32'd0; light_w4 = 4'sd7; ambient = 8'd20;
        ray_tx_min_flat = {8'd50, 8'd10}; ray_tx_max_flat = {8'd60, 8'd40};
        ray_ty_min_flat = {8'd70, 8'd20}; ray_ty_max_flat = {8'd80, 8'd50};
        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        // Draw far quad at z=100, base=80, light=4 -> (80*4)>>3 + 20 = 60 across all 4 lanes
        @(negedge clk);
        inside_tri = 4'b1111; z_in_flat = {4{8'd100}}; base_col_flat = {4{8'd80}}; light_w4 = 4'sd4;
        #1;
        if (z_pass !== 4'b1111)
            $fatal(1, "GFX3D ZPASS FAIL: z_pass=%b", z_pass);
        @(posedge clk); #1;
        if (pixel_col_flat !== {4{8'd60}} || ray_hit !== 2'b01)
            $fatal(1, "GFX3D PASS1 FAIL: col=%h ray_hit=%b", pixel_col_flat, ray_hit);

        // Draw farther quad at z=150 -> Z-buffer MUST reject all 4 lanes and keep 60!
        @(negedge clk);
        z_in_flat = {4{8'd150}}; base_col_flat = {4{8'd120}}; light_w4 = 4'sd7;
        @(posedge clk); #1;
        if (pixel_col_flat !== {4{8'd60}} || z_stored_flat !== {4{8'd100}})
            $fatal(1, "GFX3D Z-REJECT FAIL: col=%h z=%h", pixel_col_flat, z_stored_flat);

        $display("PASS: SiCore-Gfx3D external RTL simulation verified all 4 lanes Z-buffer + shading + RT-core!");
        $finish;
    end
endmodule
