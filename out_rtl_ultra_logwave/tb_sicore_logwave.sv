`timescale 1ns/1ps
module tb_sicore_logwave;
    logic        clk, rst_n, load_w;
    logic [79:0] w_in_flat;
    logic [19:0] act_west_flat;
    logic [63:0] psum_south_flat;
    logic [15:0] zero_skip_flags;

    initial begin clk = 1'b0; forever #2 clk = ~clk; end

    sicore_logwave_4x4 dut (
        .clk(clk), .rst_n(rst_n), .load_w(load_w),
        .w_in_flat(w_in_flat), .act_west_flat(act_west_flat),
        .psum_south_flat(psum_south_flat), .zero_skip_flags(zero_skip_flags)
    );

    integer t;
    logic [63:0] captured;

    initial begin
        rst_n = 1'b0; load_w = 1'b0;
        // All weights = +2^4 = +16 (5'b1_0_100)
        w_in_flat = {16{5'b1_0_100}};
        act_west_flat = 20'd0;
        captured = 64'd0;
        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        @(negedge clk); load_w = 1'b1;
        @(posedge clk); #1;
        @(negedge clk); load_w = 1'b0;
        #1;
        if (zero_skip_flags !== 16'hFFFF)
            $fatal(1, "LOGWAVE ZSKIP FAIL: flags=%h", zero_skip_flags);

        // Send +2^3 (+8) on rows 0,2 and 0 on rows 1,3 -> 2 * (16 * 8) = +256 on all 4 columns!
        for (t = 0; t < 8; t = t + 1) begin
            @(negedge clk);
            act_west_flat[4:0]   = (t == 0) ? 5'b1_0_011 : 5'd0;
            act_west_flat[9:5]   = 5'd0;
            act_west_flat[14:10] = (t == 2) ? 5'b1_0_011 : 5'd0;
            act_west_flat[19:15] = 5'd0;
            @(posedge clk); #1;
            if (t >= 3 && t < 7) begin
                captured[(t - 3)*16 +: 16] = psum_south_flat[(t - 3)*16 +: 16];
            end
        end

        if (captured !== {4{16'd256}})
            $fatal(1, "LOGWAVE FAIL: captured=%h expect all 256 (0x0100)", captured);
        $display("PASS: SiCore-LogWave external RTL verified all 4 cols LNS (+256) + zero-skip!");
        $finish;
    end
endmodule
