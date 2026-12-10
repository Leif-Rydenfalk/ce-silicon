// Self-checking testbench for SiCore-RoboticsSlamTile
module tb_robotics_slam;
    logic clk, rst_n, en, bank_we;
    logic [7:0] pa0, pa1, pa2, pa3, pa4, pa5, pa6, pa7;
    logic [7:0] pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7;
    logic [7:0] contrast_thresh, bank_desc, tol;
    logic [1:0] bank_slot;
    logic [2:0] ratio_margin;
    logic signed [7:0] dx0, dx1, dx2, dx3, dy0, dy1, dy2, dy3, hx, hy;
    logic [7:0] desc_q;
    logic       contrast_ok_q, ratio_pass_q, pose_valid_q;
    logic [1:0] best_id_q;
    logic [3:0] best1_dist_q, best2_dist_q, inlier_mask_q;
    logic [2:0] inlier_cnt_q;

    sicore_robotics_slam_tile dut (.*);
    initial clk = 1'b0;
    always #5 clk = ~clk;

    initial begin
        rst_n = 0; en = 0; bank_we = 0; bank_slot = 0; bank_desc = 0;
        pa0 = 180; pa1 = 40;  pa2 = 150; pa3 = 30;  pa4 = 20;  pa5 = 190; pa6 = 50;  pa7 = 210;
        pb0 = 60;  pb1 = 120; pb2 = 90;  pb3 = 140; pb4 = 110; pb5 = 80;  pb6 = 160; pb7 = 100;
        contrast_thresh = 40; ratio_margin = 3'd2;
        dx0 = 8'sd12; dx1 = 8'sd10; dx2 = -8'sd45; dx3 = 8'sd11;
        dy0 = -8'sd6; dy1 = -8'sd5; dy2 = 8'sd30;  dy3 = -8'sd7;
        hx = 8'sd11; hy = -8'sd6; tol = 8'd4;
        @(posedge clk); rst_n = 1; bank_we = 1;
        bank_slot = 0; bank_desc = 8'h00; @(posedge clk);
        bank_slot = 1; bank_desc = 8'hA4; @(posedge clk);
        bank_slot = 2; bank_desc = 8'hFF; @(posedge clk);
        bank_slot = 3; bank_desc = 8'h55; @(posedge clk);
        bank_we = 0; en = 1;
        @(posedge clk);
        #1;
        if (desc_q !== 8'hA5 || !contrast_ok_q || inlier_mask_q !== 4'b1011 || inlier_cnt_q !== 3'd3 || !pose_valid_q) begin
            $display("FAIL C1: desc=%h cok=%0d mask=%b cnt=%0d pv=%0d", desc_q, contrast_ok_q, inlier_mask_q, inlier_cnt_q, pose_valid_q);
            $fatal(1);
        end
        // Shift global illumination +30 -> BRIEF must remain 0xA5 while ORB matches slot 1 (d1=1, d2=3)!
        pa0 = 210; pa1 = 70;  pa2 = 180; pa3 = 60;  pa4 = 50;  pa5 = 220; pa6 = 80;  pa7 = 240;
        pb0 = 90;  pb1 = 150; pb2 = 120; pb3 = 170; pb4 = 140; pb5 = 110; pb6 = 190; pb7 = 130;
        @(posedge clk);
        #1;
        if (desc_q !== 8'hA5 || best_id_q !== 2'd1 || best1_dist_q !== 4'd1 || best2_dist_q !== 4'd4 || !ratio_pass_q) begin
            $display("FAIL C2: desc=%h bid=%0d d1=%0d d2=%0d rp=%0d", desc_q, best_id_q, best1_dist_q, best2_dist_q, ratio_pass_q);
            $fatal(1);
        end
        $display("PASS: SiCore-RoboticsSlamTile (BRIEF=A5 +30lux inv + ORB slot=1 d=1/4 + RANSAC 3/4 PASS)!");
        $finish;
    end
endmodule
