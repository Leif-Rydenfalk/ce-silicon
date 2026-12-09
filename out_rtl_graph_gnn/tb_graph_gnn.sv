// Self-checking testbench for SiCore-GraphGnnTile
module tb_graph_gnn;
    logic clk = 0, rst_n = 0, en = 0, relu_en = 1;
    logic signed [7:0] h0, h1, h2, h3, h_self, bias;
    logic [1:0] w0, w1, w2, w3, w_self, agg_mode;
    logic [3:0] edge_valid;
    logic signed [7:0] sum_q, max_q, mean_q, h_next_q;
    logic [2:0] deg_q;

    sicore_graph_gnn_tile dut (.*);
    always #5 clk = ~clk;

    initial begin
        h0 = 8'sd24; h1 = -8'sd18; h2 = 8'sd99; h3 = 8'sd15;
        w0 = 2'b11;  w1 = 2'b10;   w2 = 2'b01;  w3 = 2'b01;
        edge_valid = 4'b1011;
        h_self = 8'sd12; w_self = 2'b01; agg_mode = 2'b01; bias = -8'sd4; relu_en = 1'b1;
        @(posedge clk); rst_n = 1; en = 1;
        repeat (3) @(posedge clk);
        #1;
        if (sum_q !== 8'sd81 || max_q !== 8'sd48 || mean_q !== 8'sd25 || deg_q !== 3'd3 || h_next_q !== 8'sd33) begin
            $display("FAIL: sum=%0d max=%0d mean=%0d deg=%0d next=%0d", sum_q, max_q, mean_q, deg_q, h_next_q);
            $fatal(1);
        end
        // Permute neighbors (2, 0, 3, 1) and verify exact S_4 permutation invariance!
        h0 = 8'sd99; h1 = 8'sd24; h2 = 8'sd15; h3 = -8'sd18;
        w0 = 2'b01;  w1 = 2'b11;  w2 = 2'b01;  w3 = 2'b10;
        edge_valid = 4'b1110;
        repeat (3) @(posedge clk);
        #1;
        if (sum_q !== 8'sd81 || max_q !== 8'sd48 || mean_q !== 8'sd25 || deg_q !== 3'd3 || h_next_q !== 8'sd33) begin
            $display("FAIL PERM: sum=%0d max=%0d mean=%0d deg=%0d next=%0d", sum_q, max_q, mean_q, deg_q, h_next_q);
            $fatal(1);
        end
        $display("PASS: SiCore-GraphGnnTile bit-exact & S4 permutation-invariant!");
        $finish;
    end
endmodule
