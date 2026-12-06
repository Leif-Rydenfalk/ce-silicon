`timescale 1ns/1ps
module tb_sicore_xnorpop;
    logic         clk, rst_n, load_w;
    logic [255:0] w_in_flat;
    logic [31:0]  act_west_flat;
    logic [63:0]  psum_south_flat;

    initial begin clk = 1'b0; forever #2 clk = ~clk; end

    sicore_xnorpop_4x8 dut (
        .clk(clk), .rst_n(rst_n), .load_w(load_w),
        .w_in_flat(w_in_flat), .act_west_flat(act_west_flat),
        .psum_south_flat(psum_south_flat)
    );

    integer t;
    logic [63:0] captured;

    initial begin
        rst_n = 1'b0; load_w = 1'b0;
        w_in_flat = {32{8'hAA}};
        act_west_flat = 32'd0;
        captured = 64'd0;
        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        @(negedge clk); load_w = 1'b1;
        @(posedge clk); #1;
        @(negedge clk); load_w = 1'b0;

        // Skewed wave: every row gets 0xAA matching w=0xAA -> each PE outputs +8 -> 4 rows = +32 per col!
        for (t = 0; t < 12; t = t + 1) begin
            @(negedge clk);
            act_west_flat[7:0]   = (t == 0) ? 8'hAA : 8'd0;
            act_west_flat[15:8]  = (t == 1) ? 8'hAA : 8'd0;
            act_west_flat[23:16] = (t == 2) ? 8'hAA : 8'd0;
            act_west_flat[31:24] = (t == 3) ? 8'hAA : 8'd0;
            @(posedge clk); #1;
            if (t >= 3 && t < 11) begin
                captured[(t - 3)*8 +: 8] = psum_south_flat[(t - 3)*8 +: 8];
            end
        end

        if (captured !== {8{8'd32}})
            $fatal(1, "XNORPOP FAIL: captured=%h expect all 32 (0x20)", captured);
        $display("PASS: SiCore-XnorPop external RTL verified all 8 cols (256 XNOR-MACs = +32)!");
        $finish;
    end
endmodule
