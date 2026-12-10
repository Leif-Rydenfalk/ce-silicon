// Self-checking testbench for SiCore-BioBciTile
module tb_bio_bci;
    logic              clk, rst_n, en, click_q;
    logic signed [7:0] hx0, hx1, hx2, hx3, ch0, ch1, ch2, ch3, s0_q, s1_q, vx_q, vy_q;
    logic signed [8:0] d0_q, d1_q;
    logic        [7:0] haar_thr, spike_thr, peak_neo_q, total_spikes_q;
    logic        [1:0] wx0, wx1, wx2, wx3, wy0, wy1, wy2, wy3, denoise_mask_q;
    logic        [2:0] click_thr, spike_cnt_q;
    logic        [3:0] spike_mask_q;

    sicore_bio_bci_tile dut (.*);
    initial clk = 1'b0;
    always #5 clk = ~clk;

    initial begin
        rst_n = 0; en = 0;
        hx0 = -8'sd10; hx1 = 8'sd50; hx2 = 8'sd12; hx3 = 8'sd16; haar_thr = 8'd30;
        ch0 = 8'sd20; ch1 = 8'sd20; ch2 = 8'sd20; ch3 = 8'sd20; spike_thr = 8'd80;
        wx0 = 2'd1; wx1 = 2'd2; wx2 = 2'd0; wx3 = 2'd1;
        wy0 = 2'd0; wy1 = 2'd0; wy2 = 2'd1; wy3 = 2'd3;
        click_thr = 3'd2;
        @(posedge clk); rst_n = 1; en = 1;
        @(posedge clk); #1;
        if (s0_q !== 8'sd20 || s1_q !== 8'sd14 || d0_q !== 9'sd60 || d1_q !== 9'sd4 || denoise_mask_q !== 2'b01) begin
            $display("FAIL C1: s0=%0d s1=%0d d0=%0d d1=%0d hm=%b", s0_q, s1_q, d0_q, d1_q, denoise_mask_q); $fatal(1);
        end
        ch0 = 8'sd90; ch2 = 8'sd80;
        @(posedge clk); #1;
        ch0 = 8'sd20; ch2 = 8'sd20;
        @(posedge clk); #1;
        if (spike_mask_q !== 4'b0101 || spike_cnt_q !== 3'd2 || peak_neo_q !== 8'd140) begin
            $display("FAIL C3: sm=%b sc=%0d pk=%0d", spike_mask_q, spike_cnt_q, peak_neo_q); $fatal(1);
        end
        @(posedge clk); #1;
        if (vx_q !== 8'sd16 || vy_q !== 8'sd16 || click_q !== 1'b1 || total_spikes_q !== 8'd2) begin
            $display("FAIL C4: vx=%0d vy=%0d clk=%b tot=%0d", vx_q, vy_q, click_q, total_spikes_q); $fatal(1);
        end
        $display("PASS: SiCore-BioBciTile (HaarLift4 + NEO-L1 4ch=0101@140 + MotorIntent=(+16,+16,Click) PASS)!");
        $finish;
    end
endmodule
