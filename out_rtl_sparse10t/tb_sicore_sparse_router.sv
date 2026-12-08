`timescale 1ns/1ps
module tb_sicore_sparse_router;
    logic        clk, rst_n, load_w;
    logic [31:0] rscore_flat, w_trit_flat, act_west_flat;
    logic [1:0]  top1_id;
    logic [7:0]  top1_score;
    logic [63:0] psum_south_flat;

    initial begin clk = 1'b0; forever #2 clk = ~clk; end

    sicore_sparse_router dut (
        .clk(clk), .rst_n(rst_n), .load_w(load_w),
        .rscore_flat(rscore_flat), .w_trit_flat(w_trit_flat),
        .act_west_flat(act_west_flat), .top1_id(top1_id),
        .top1_score(top1_score), .psum_south_flat(psum_south_flat)
    );

    integer t;
    logic [63:0] captured;

    initial begin
        rst_n = 1'b0; load_w = 1'b0;
        rscore_flat = { -8'sd10, 8'sd127, -8'sd128, 8'sd40 }; // expert 2 wins (+127)!
        w_trit_flat = {16{2'b01}}; // all +1
        act_west_flat = 32'd0;
        captured = 64'd0;
        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        @(negedge clk); load_w = 1'b1;
        @(posedge clk); #1;
        if (top1_id !== 2'd2 || $signed(top1_score) !== 8'sd127)
            $fatal(1, "ROUTER FAIL: id=%0d score=%0d expect id=2 score=127", top1_id, $signed(top1_score));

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
            $fatal(1, "SPARSE CIM FAIL: captured=%h expect all 100 (0x0064)", captured);
        $display("PASS: SiCore-SparseRouter external RTL verified Product-Key Top-1 Router (id=2,+127) + 4x4 1.58b CIM (+100)!");
        $finish;
    end
endmodule
