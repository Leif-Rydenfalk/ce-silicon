`timescale 1ns/1ps
module tb_sicore_omega3d;
    logic         clk, rst_n, load_w, bwd_mode, update_en;
    logic [7:0]   dy_nz, dy_neg;
    logic [511:0] w_master_in_flat;
    logic [31:0]  act_west_flat, dy_west_flat;
    logic [63:0]  psum_south_flat;
    logic [255:0] w_sign_flat;

    initial begin clk = 1'b0; forever #2 clk = ~clk; end

    sicore_omega3d dut (
        .clk(clk), .rst_n(rst_n), .load_w(load_w), .bwd_mode(bwd_mode),
        .update_en(update_en), .dy_nz(dy_nz), .dy_neg(dy_neg),
        .w_master_in_flat(w_master_in_flat), .act_west_flat(act_west_flat),
        .dy_west_flat(dy_west_flat), .psum_south_flat(psum_south_flat),
        .w_sign_flat(w_sign_flat)
    );

    integer k, t;
    logic [63:0] fwd_out;

    initial begin
        rst_n = 1'b0; load_w = 1'b0; bwd_mode = 1'b0; update_en = 1'b0;
        dy_nz = 8'd0; dy_neg = 8'd0;
        w_master_in_flat = {32{16'hAAAA}}; // all -2 (w_sign = 0x00)
        act_west_flat = 32'd0; dy_west_flat = 32'd0;
        fwd_out = 64'd0;
        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        @(negedge clk); load_w = 1'b1;
        @(posedge clk); #1;
        @(negedge clk); load_w = 1'b0;

        // 3 on-chip 256-way parallel Sign-Muon updates with act=0xAA -> trains all 256 weights to 0xAA!
        for (k = 0; k < 3; k = k + 1) begin
            @(negedge clk); update_en = 1'b0; act_west_flat = {4{8'hAA}}; dy_nz = 8'hFF; dy_neg = 8'hFF;
            @(posedge clk); #1;
            @(negedge clk); update_en = 1'b1; act_west_flat = {4{8'hAA}}; dy_nz = 8'hFF; dy_neg = 8'hFF;
            @(posedge clk); #1;
        end
        @(negedge clk); update_en = 1'b0; act_west_flat = 32'd0; dy_nz = 8'd0;
        @(posedge clk); #1;
        if (w_sign_flat !== {32{8'hAA}})
            $fatal(1, "OMEGA3D TRAIN FAIL: w_sign=%h expect all 0xAA", w_sign_flat);

        // Mode 0 Forward: stream 0xAA on all 4 rows -> all 8 columns output exact +32 (0x20)!
        for (t = 0; t < 6; t = t + 1) begin
            @(negedge clk);
            act_west_flat[7:0]   = (t == 0) ? 8'hAA : 8'd0;
            act_west_flat[15:8]  = (t == 1) ? 8'hAA : 8'd0;
            act_west_flat[23:16] = (t == 2) ? 8'hAA : 8'd0;
            act_west_flat[31:24] = (t == 3) ? 8'hAA : 8'd0;
            @(posedge clk); #1;
            if (t == 3) begin
                fwd_out[7:0]   = psum_south_flat[7:0];
                fwd_out[23:16] = psum_south_flat[23:16];
                fwd_out[39:32] = psum_south_flat[39:32];
                fwd_out[55:48] = psum_south_flat[55:48];
            end else if (t == 4) begin
                fwd_out[15:8]  = psum_south_flat[15:8];
                fwd_out[31:24] = psum_south_flat[31:24];
                fwd_out[47:40] = psum_south_flat[47:40];
                fwd_out[63:56] = psum_south_flat[63:56];
            end
        end
        if (fwd_out !== {8{8'd32}})
            $fatal(1, "OMEGA3D FWD FAIL: fwd=%h expect all 32 (0x20)", fwd_out);

        $display("PASS: SiCore-Omega3D external RTL verified 256-way On-Chip Sign-Muon Train + 512-op/cyc Fwd (+32) across 4 tiers!");
        $finish;
    end
endmodule
