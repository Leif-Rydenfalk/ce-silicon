`timescale 1ns/1ps
module tb_sicore_zeromul_norm_block;
    logic clk = 0, rst_n = 0, load_w = 0, w2_mode = 1, override_dense = 0, do_relu = 1;
    logic [1:0]  w_row_sel = 0;
    logic [7:0]  w_in_col_flat = 0;
    logic [31:0] x_in_flat = 0, moe_scores_flat = 0;
    logic [9:0]  l1_in_q, l1_out_q;
    logic [3:0]  expert_mask_q;
    logic [31:0] xn_flat, y_res_flat, y_norm_flat;

    sicore_zeromul_norm_block dut (.*);
    always #5 clk = ~clk;
    task automatic tick(); @(posedge clk); #1; endtask

    initial begin
        rst_n = 0; tick();
        rst_n = 1;

        load_w = 1;
        w_row_sel = 2'd0; w_in_col_flat = {2'b01, 2'b01, 2'b01, 2'b01}; tick();
        w_row_sel = 2'd1; w_in_col_flat = {2'b10, 2'b10, 2'b10, 2'b10}; tick();
        w_row_sel = 2'd2; w_in_col_flat = {2'b01, 2'b01, 2'b01, 2'b01}; tick();
        w_row_sel = 2'd3; w_in_col_flat = {2'b00, 2'b00, 2'b00, 2'b00}; tick();
        load_w = 0;

        x_in_flat       = {8'sd64, -8'sd64, 8'sd64, 8'sd64};
        moe_scores_flat = {8'sd95, 8'sd5, 8'sd80, -8'sd10};
        repeat (14) tick();

        if (l1_in_q !== 10'd256 || l1_out_q !== 10'd272 || expert_mask_q !== 4'b1010 ||
            $signed(y_res_flat[7:0])   !== 8'sd64  ||
            $signed(y_res_flat[15:8])  !== 8'sd72  ||
            $signed(y_res_flat[23:16]) !== -8'sd64 ||
            $signed(y_res_flat[31:24]) !== 8'sd72) begin
            $display("FAIL: l1_in=%0d l1_out=%0d mask=%b y_res=(%0d,%0d,%0d,%0d)",
                l1_in_q, l1_out_q, expert_mask_q,
                $signed(y_res_flat[7:0]), $signed(y_res_flat[15:8]),
                $signed(y_res_flat[23:16]), $signed(y_res_flat[31:24]));
            $fatal(1);
        end
        $display("PASS: l1_in=%0d xn=(%0d,%0d,%0d,%0d) y_res=(%0d,%0d,%0d,%0d) l1_out=%0d y_norm=(%0d,%0d,%0d,%0d)",
            l1_in_q,
            $signed(xn_flat[7:0]), $signed(xn_flat[15:8]), $signed(xn_flat[23:16]), $signed(xn_flat[31:24]),
            $signed(y_res_flat[7:0]), $signed(y_res_flat[15:8]), $signed(y_res_flat[23:16]), $signed(y_res_flat[31:24]),
            l1_out_q,
            $signed(y_norm_flat[7:0]), $signed(y_norm_flat[15:8]), $signed(y_norm_flat[23:16]), $signed(y_norm_flat[31:24]));
        $finish;
    end
endmodule
