// Top-level SiCore-RoboticsSlamTile (BRIEF8 + ORB Hamming4/Lowe Ratio + RANSAC4)
module sicore_robotics_slam_tile (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              en,
    input  logic        [7:0] pa0, pa1, pa2, pa3, pa4, pa5, pa6, pa7,
    input  logic        [7:0] pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7,
    input  logic        [7:0] contrast_thresh,
    input  logic              bank_we,
    input  logic        [1:0] bank_slot,
    input  logic        [7:0] bank_desc,
    input  logic        [2:0] ratio_margin,
    input  logic signed [7:0] dx0, dx1, dx2, dx3,
    input  logic signed [7:0] dy0, dy1, dy2, dy3,
    input  logic signed [7:0] hx, hy,
    input  logic        [7:0] tol,
    output logic        [7:0] desc_q,
    output logic              contrast_ok_q,
    output logic        [1:0] best_id_q,
    output logic        [3:0] best1_dist_q,
    output logic        [3:0] best2_dist_q,
    output logic              ratio_pass_q,
    output logic        [3:0] inlier_mask_q,
    output logic        [2:0] inlier_cnt_q,
    output logic              pose_valid_q
);
    brief_desc_gen8 u_brief (
        .clk(clk), .rst_n(rst_n), .en(en),
        .pa0(pa0), .pa1(pa1), .pa2(pa2), .pa3(pa3), .pa4(pa4), .pa5(pa5), .pa6(pa6), .pa7(pa7),
        .pb0(pb0), .pb1(pb1), .pb2(pb2), .pb3(pb3), .pb4(pb4), .pb5(pb5), .pb6(pb6), .pb7(pb7),
        .contrast_thresh(contrast_thresh),
        .desc_q(desc_q), .contrast_ok_q(contrast_ok_q)
    );

    orb_hamming_match4 u_orb (
        .clk(clk), .rst_n(rst_n), .en(en),
        .bank_we(bank_we), .bank_slot(bank_slot), .bank_desc(bank_desc),
        .query_desc(desc_q), .ratio_margin(ratio_margin),
        .best_id_q(best_id_q), .best1_dist_q(best1_dist_q), .best2_dist_q(best2_dist_q),
        .ratio_pass_q(ratio_pass_q)
    );

    ransac_inlier_vote4 u_ransac (
        .clk(clk), .rst_n(rst_n), .en(en),
        .dx0(dx0), .dx1(dx1), .dx2(dx2), .dx3(dx3),
        .dy0(dy0), .dy1(dy1), .dy2(dy2), .dy3(dy3),
        .hx(hx), .hy(hy), .tol(tol),
        .inlier_mask_q(inlier_mask_q), .inlier_cnt_q(inlier_cnt_q), .pose_valid_q(pose_valid_q)
    );
endmodule
