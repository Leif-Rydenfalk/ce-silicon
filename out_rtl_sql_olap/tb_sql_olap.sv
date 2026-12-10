// Self-checking testbench for SiCore-SqlOlapsTile
module tb_sql_olap;
    logic clk, rst_n, en;
    logic [7:0] x0, x1, x2, x3, pred_lo, pred_hi, v0, v1, v2, v3;
    logic [3:0] match_mask_q;
    logic [2:0] match_cnt_q, cnt_q;
    logic [7:0] s0_q, s1_q, s2_q, s3_q, max_q;
    logic [9:0] sum_q;

    sicore_sql_olap_tile dut (.*);
    initial clk = 1'b0;
    always #5 clk = ~clk;

    initial begin
        rst_n = 0; en = 0;
        x0 = 8'd140; x1 = 8'd45; x2 = 8'd220; x3 = 8'd80;
        pred_lo = 8'd40; pred_hi = 8'd150;
        v0 = 8'd50; v1 = 8'd120; v2 = 8'd200; v3 = 8'd90;
        @(posedge clk); rst_n = 1; en = 1;
        @(posedge clk);
        #1;
        if (match_mask_q !== 4'b1011 || match_cnt_q !== 3'd3 ||
            s0_q !== 8'd45 || s1_q !== 8'd80 || s2_q !== 8'd140 || s3_q !== 8'd220) begin
            $display("FAIL C1: mask=%b cnt=%0d s=%0d,%0d,%0d,%0d", match_mask_q, match_cnt_q, s0_q, s1_q, s2_q, s3_q);
            $fatal(1);
        end
        @(posedge clk);
        #1;
        if (sum_q !== 10'd260 || max_q !== 8'd120 || cnt_q !== 3'd3) begin
            $display("FAIL C2: sum=%0d max=%0d cnt=%0d", sum_q, max_q, cnt_q);
            $fatal(1);
        end
        $display("PASS: SiCore-SqlOlapsTile (Filter=1011 + Sort=[45,80,140,220] + GroupBy=260/120/3 PASS)!");
        $finish;
    end
endmodule
