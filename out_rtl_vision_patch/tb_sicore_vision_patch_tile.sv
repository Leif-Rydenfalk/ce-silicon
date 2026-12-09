// Auto-generated self-checking testbench for SiCore-VisionPatchTile v2 (Verilator & Icarus Verilog)
module tb_sicore_vision_patch_tile;
    logic              clk = 0, rst_n = 0, en = 0;
    logic signed [7:0] p00 = 8'sd80, p01 = -8'sd40, p10 = 8'sd60, p11 = -8'sd20;
    logic [1:0]        w0_0 = 2'd1, w0_1 = 2'd3, w0_2 = 2'd2, w0_3 = 2'd0;
    logic [1:0]        w1_0 = 2'd3, w1_1 = 2'd1, w1_2 = 2'd1, w1_3 = 2'd2;
    logic signed [7:0] bias0 = 8'sd8, bias1 = -8'sd4;
    logic [1:0]        sh_out = 2'd2;
    logic [2:0]        oct0 = 3'd1, oct1 = 3'd3;
    logic signed [7:0] aux_x = 8'sd48, aux_y = -8'sd32;
    logic [7:0]        sal_thresh = 8'd30;

    logic signed [7:0] tok0_q, tok1_q, relu0_q, relu1_q;
    logic              nz0_q, nz1_q;
    logic signed [7:0] rope0_rx, rope0_ry, rope1_rx, rope1_ry;
    logic signed [7:0] pool_max_q, pool_avg_q;
    logic [7:0]        pool_sal_q;
    logic              pool_keep_q;

    sicore_vision_patch_tile dut (.*);

    task automatic tick;
        #5 clk = 1; #5 clk = 0;
    endtask

    initial begin
        rst_n = 0; tick(); rst_n = 1; en = 1;
        // Cycle 1: latch PatchConv2x2 outputs (62, -26)
        tick(); #1;
        if (tok0_q !== 8'sd62 || tok1_q !== -8'sd26 || relu0_q !== 8'sd62 || relu1_q !== 8'sd0 || !nz0_q || !nz1_q)
            $fatal(1, "PatchConv2x2 fail: tok0=%0d tok1=%0d", tok0_q, tok1_q);

        // Check 2D Axial RoPE (oct0=1 on (62,-26) -> xd=47, yd=-19 -> rx=66, ry=28; oct1=3 on (48,-32) -> xd=36, yd=-24 -> rx=-12, ry=60)
        if (rope0_rx !== 8'sd66 || rope0_ry !== 8'sd28 || rope1_rx !== -8'sd12 || rope1_ry !== 8'sd60)
            $fatal(1, "Rope2D fail: r0=(%0d,%0d) r1=(%0d,%0d)", rope0_rx, rope0_ry, rope1_rx, rope1_ry);

        // Cycle 2: latch Stage-1 2D-RoPE pipeline registers (rope0_q=(66,28), rope1_q=(-12,60))
        tick(); #1;
        // Cycle 3: latch Stage-2 SpatialPool2x2 on [66, 28, -12, 60] -> max=66, avg=35, sal=41, keep=1
        tick(); #1;
        if (pool_max_q !== 8'sd66 || pool_avg_q !== 8'sd35 || pool_sal_q !== 8'd41 || !pool_keep_q)
            $fatal(1, "SpatialPool2x2 fail: max=%0d avg=%0d sal=%0d keep=%0b", pool_max_q, pool_avg_q, pool_sal_q, pool_keep_q);

        $display("PASS: SiCore-VisionPatchTile v2 (PatchConv=[%0d,%0d] | 2D-RoPE=[%0d,%0d] | Pool max=%0d avg=%0d sal=%0d keep=%0b PASS)!",
                 tok0_q, tok1_q, rope0_rx, rope0_ry, pool_max_q, pool_avg_q, pool_sal_q, pool_keep_q);
        $finish;
    end
endmodule
