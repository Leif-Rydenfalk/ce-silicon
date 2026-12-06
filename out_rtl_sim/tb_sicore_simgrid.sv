`timescale 1ns/1ps
module tb_sicore_simgrid;
    logic         clk, rst_n, step_en, load_en, mode_wave;
    logic [7:0]   boundary_val;
    logic [127:0] u_init_flat, u_cur_flat;

    initial begin clk = 1'b0; forever #2 clk = ~clk; end

    sicore_simgrid_4x4 dut (
        .clk(clk), .rst_n(rst_n), .step_en(step_en), .load_en(load_en),
        .mode_wave(mode_wave), .boundary_val(boundary_val),
        .u_init_flat(u_init_flat), .u_cur_flat(u_cur_flat)
    );

    initial begin
        rst_n = 1'b0; step_en = 1'b0; load_en = 1'b0; mode_wave = 1'b0;
        boundary_val = 8'd20;
        u_init_flat = {16{8'd20}};
        u_init_flat[5*8 +: 8]  = 8'd240; // (1,1)
        u_init_flat[6*8 +: 8]  = 8'd240; // (1,2)
        u_init_flat[9*8 +: 8]  = 8'd240; // (2,1)
        u_init_flat[10*8 +: 8] = 8'd240; // (2,2)
        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        @(negedge clk); step_en = 1'b1; load_en = 1'b1;
        @(posedge clk); #1;
        @(negedge clk); load_en = 1'b0;
        // Heat step 1: check all 16 cells (corners=20, edges=75, interior 2x2=130)
        @(posedge clk); #1;
        if (u_cur_flat !== {
            8'd20,  8'd75,  8'd75,  8'd20,
            8'd75,  8'd130, 8'd130, 8'd75,
            8'd75,  8'd130, 8'd130, 8'd75,
            8'd20,  8'd75,  8'd75,  8'd20
        })
            $fatal(1, "SIMGRID HEAT FAIL: grid=%h", u_cur_flat);
        $display("PASS: SiCore-SimGrid3D external RTL simulation verified all 16 cells exact 2D heat PDE!");
        $finish;
    end
endmodule
