`timescale 1ns/1ps
module tb_sicore_sparse_pod_tile;
    logic        clk, rst_n, load_w;
    logic [31:0] sa_flat, sb_flat, w_trit_flat, act_west_flat;
    logic [15:0] cam_tags_flat;
    logic [3:0]  cam_valid, exp1_id, exp2_id;
    logic signed [8:0] exp1_score, exp2_score;
    logic        hit1, hit2;
    logic [1:0]  slot1, slot2;
    logic [63:0] psum_south_flat;

    initial begin clk = 1'b0; forever #2 clk = ~clk; end

    sicore_sparse_pod_tile dut (
        .clk(clk), .rst_n(rst_n), .load_w(load_w),
        .sa_flat(sa_flat), .sb_flat(sb_flat),
        .cam_tags_flat(cam_tags_flat), .cam_valid(cam_valid),
        .w_trit_flat(w_trit_flat), .act_west_flat(act_west_flat),
        .exp1_id(exp1_id), .exp2_id(exp2_id),
        .exp1_score(exp1_score), .exp2_score(exp2_score),
        .hit1(hit1), .slot1(slot1), .hit2(hit2), .slot2(slot2),
        .psum_south_flat(psum_south_flat)
    );

    integer t;
    logic [63:0] captured;

    initial begin
        rst_n = 1'b0; load_w = 1'b0;
        // Hot tags: slot0=2, slot1=11, slot2=7, slot3=14
        cam_tags_flat = {4'd14, 4'd7, 4'd11, 4'd2};
        cam_valid = 4'b1111;
        // Case: sa=[0,60,55,-20], sb=[0,10,40,50] -> Top1={1,3}=7 (110, HOT slot2), Top2={2,3}=11 (105, HOT slot1)!
        sa_flat = {-8'sd20, 8'sd55, 8'sd60, 8'sd0};
        sb_flat = { 8'sd50, 8'sd40, 8'sd10, 8'sd0};
        w_trit_flat = {16{2'b01}};
        act_west_flat = 32'd0;
        captured = 64'd0;
        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        @(negedge clk); load_w = 1'b1;
        @(posedge clk); #1;
        if (exp1_id !== 4'd7 || exp1_score !== 9'sd110 || exp2_id !== 4'd11 || exp2_score !== 9'sd105)
            $fatal(1, "PK2D FAIL: e1=(%0d,%0d) e2=(%0d,%0d)", exp1_id, exp1_score, exp2_id, exp2_score);
        if (hit1 !== 1'b1 || slot1 !== 2'd2 || hit2 !== 1'b1 || slot2 !== 2'd1)
            $fatal(1, "CAM FAIL: h1=%b s1=%0d h2=%b s2=%0d", hit1, slot1, hit2, slot2);

        @(negedge clk); load_w = 1'b0;
        for (t = 0; t < 8; t = t + 1) begin
            @(negedge clk);
            act_west_flat[7:0]   = (t == 0) ? 8'sd10 : 8'd0;
            act_west_flat[15:8]  = (t == 1) ? 8'sd20 : 8'd0;
            act_west_flat[23:16] = (t == 2) ? 8'sd30 : 8'd0;
            act_west_flat[31:24] = (t == 3) ? 8'sd40 : 8'd0;
            @(posedge clk); #1;
            if (t >= 3 && t < 7) begin
                captured[(t - 3)*16 +: 16] = psum_south_flat[(t - 3)*16 +: 16];
            end
        end
        if (captured !== {4{16'sd100}})
            $fatal(1, "POD TILE CIM FAIL: captured=%h", captured);
        $display("PASS: SiCore-SparsePodTile external RTL verified 2D PK Top-2 (7,+110 / 11,+105) + Dual Hot-CAM (slots 2,1) + 4x4 1.58b CIM (+100)!");
        $finish;
    end
endmodule
