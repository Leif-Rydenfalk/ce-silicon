`timescale 1ns/1ps
module tb_sicore_hypertrain3d;
    logic         clk, rst_n, load_w, bwd_mode, update_en;
    logic [127:0] w_master_in_flat, psum_south_flat, master_w_flat;
    logic [31:0]  act_west_flat, dy_west_flat;

    initial begin clk = 1'b0; forever #2 clk = ~clk; end

    sicore_hypertrain3d dut (
        .clk(clk), .rst_n(rst_n), .load_w(load_w), .bwd_mode(bwd_mode),
        .update_en(update_en), .w_master_in_flat(w_master_in_flat),
        .act_west_flat(act_west_flat), .dy_west_flat(dy_west_flat),
        .psum_south_flat(psum_south_flat), .master_w_flat(master_w_flat)
    );

    integer k, t;
    logic [127:0] fwd_out, bwd_out;

    initial begin
        rst_n = 1'b0; load_w = 1'b0; bwd_mode = 1'b0; update_en = 1'b0;
        w_master_in_flat = 128'd0; act_west_flat = 32'd0; dy_west_flat = 32'd0;
        fwd_out = 128'd0; bwd_out = 128'd0;
        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        // Load all 32 master weights = 0
        @(negedge clk); load_w = 1'b1;
        @(posedge clk); #1;
        @(negedge clk); load_w = 1'b0;

        // Apply 2 on-chip local Sign-Muon updates with act=+10, dy=-10 -> inc_dir=1 -> master_w: 0 -> +2 (w_trit = +1!)
        for (k = 0; k < 2; k = k + 1) begin
            @(negedge clk); update_en = 1'b0; act_west_flat = {4{8'sd10}}; dy_west_flat = {4{-8'sd10}};
            @(posedge clk); #1;
            @(negedge clk); update_en = 1'b1; act_west_flat = {4{8'sd10}}; dy_west_flat = {4{-8'sd10}};
            @(posedge clk); #1;
        end
        @(negedge clk); update_en = 1'b0; act_west_flat = 32'd0; dy_west_flat = 32'd0;
        @(posedge clk); #1;

        if (master_w_flat !== {32{4'sd2}})
            $fatal(1, "HYPERTRAIN UPDATE FAIL: mw=%h expect all 2", master_w_flat);

        // Mode 0 Forward: stream act=+5 on all 4 rows -> 4 * (+1 * 5) = +20 on all 8 cols!
        for (t = 0; t < 6; t = t + 1) begin
            @(negedge clk);
            act_west_flat[7:0]   = (t == 0) ? 8'sd5 : 8'd0;
            act_west_flat[15:8]  = (t == 1) ? 8'sd5 : 8'd0;
            act_west_flat[23:16] = (t == 2) ? 8'sd5 : 8'd0;
            act_west_flat[31:24] = (t == 3) ? 8'sd5 : 8'd0;
            @(posedge clk); #1;
            if (t == 3) begin
                fwd_out[15:0]   = psum_south_flat[15:0];
                fwd_out[47:32]  = psum_south_flat[47:32];
                fwd_out[79:64]  = psum_south_flat[79:64];
                fwd_out[111:96] = psum_south_flat[111:96];
            end else if (t == 4) begin
                fwd_out[31:16]   = psum_south_flat[31:16];
                fwd_out[63:48]   = psum_south_flat[63:48];
                fwd_out[95:80]   = psum_south_flat[95:80];
                fwd_out[127:112] = psum_south_flat[127:112];
            end
        end
        if (fwd_out !== {8{16'sd20}})
            $fatal(1, "HYPERTRAIN FWD FAIL: fwd=%h expect all 20", fwd_out);

        // Mode 1 Backward: reuse exact same stationary weights with dy=-3 -> 4 * (+1 * -3) = -12 on all 8 cols!
        @(negedge clk); bwd_mode = 1'b1; act_west_flat = 32'd0;
        for (t = 0; t < 6; t = t + 1) begin
            @(negedge clk);
            dy_west_flat[7:0]   = (t == 0) ? -8'sd3 : 8'd0;
            dy_west_flat[15:8]  = (t == 1) ? -8'sd3 : 8'd0;
            dy_west_flat[23:16] = (t == 2) ? -8'sd3 : 8'd0;
            dy_west_flat[31:24] = (t == 3) ? -8'sd3 : 8'd0;
            @(posedge clk); #1;
            if (t == 3) begin
                bwd_out[15:0]   = psum_south_flat[15:0];
                bwd_out[47:32]  = psum_south_flat[47:32];
                bwd_out[79:64]  = psum_south_flat[79:64];
                bwd_out[111:96] = psum_south_flat[111:96];
            end else if (t == 4) begin
                bwd_out[31:16]   = psum_south_flat[31:16];
                bwd_out[63:48]   = psum_south_flat[63:48];
                bwd_out[95:80]   = psum_south_flat[95:80];
                bwd_out[127:112] = psum_south_flat[127:112];
            end
        end
        if (bwd_out !== {8{-16'sd12}})
            $fatal(1, "HYPERTRAIN BWD FAIL: bwd=%h expect all -12", bwd_out);

        $display("PASS: SiCore-HyperTrain3D external RTL verified On-Chip Sign-Muon Train + Fwd (+20) + Bwd (-12) across all 4 tiers!");
        $finish;
    end
endmodule
