// Pure-RTL Zero-Multiplier 4-Correspondence RANSAC Geometric Consensus Engine
module ransac_inlier_vote4 (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              en,
    input  logic signed [7:0] dx0, dx1, dx2, dx3,
    input  logic signed [7:0] dy0, dy1, dy2, dy3,
    input  logic signed [7:0] hx, hy,
    input  logic        [7:0] tol,
    output logic        [3:0] inlier_mask_q,
    output logic        [2:0] inlier_cnt_q,
    output logic              pose_valid_q
);
    function automatic logic [8:0] abs_diff_s8(input logic signed [7:0] a, input logic signed [7:0] c);
        logic signed [8:0] d;
        begin
            d = {a[7], a} - {c[7], c};
            abs_diff_s8 = d[8] ? (-d) : d;
        end
    endfunction

    logic [3:0] mask_c;
    logic [2:0] cnt_c;
    logic [9:0] e0, e1, e2, e3;

    always_comb begin
        e0 = {1'b0, abs_diff_s8(dx0, hx)} + {1'b0, abs_diff_s8(dy0, hy)};
        e1 = {1'b0, abs_diff_s8(dx1, hx)} + {1'b0, abs_diff_s8(dy1, hy)};
        e2 = {1'b0, abs_diff_s8(dx2, hx)} + {1'b0, abs_diff_s8(dy2, hy)};
        e3 = {1'b0, abs_diff_s8(dx3, hx)} + {1'b0, abs_diff_s8(dy3, hy)};
        mask_c = {(e3 <= {2'd0, tol}), (e2 <= {2'd0, tol}), (e1 <= {2'd0, tol}), (e0 <= {2'd0, tol})};
        cnt_c  = {2'd0, mask_c[0]} + {2'd0, mask_c[1]} + {2'd0, mask_c[2]} + {2'd0, mask_c[3]};
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            inlier_mask_q <= 4'd0;
            inlier_cnt_q  <= 3'd0;
            pose_valid_q  <= 1'b0;
        end else if (en) begin
            inlier_mask_q <= mask_c;
            inlier_cnt_q  <= cnt_c;
            pose_valid_q  <= (cnt_c >= 3'd3);
        end
    end
endmodule
