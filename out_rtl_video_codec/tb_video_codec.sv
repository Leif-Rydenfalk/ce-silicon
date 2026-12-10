// Self-checking testbench for SiCore-VideoCodecTile
module tb_video_codec;
    logic clk = 0, rst_n = 0, en = 0, ref_we = 0;
    logic [1:0] ref_slot = 0, q_sh = 0;
    logic [7:0] ref0, ref1, ref2, ref3, cur0, cur1, cur2, cur3;
    logic [7:0] p1, p0, q0, q1, beta;
    logic [1:0] best_mv_q;
    logic [9:0] best_sad_q;
    logic signed [7:0] res0_q, res1_q, res2_q, res3_q, c0_q, c1_q, c2_q, c3_q;
    logic [3:0] cbp_mask_q;
    logic [7:0] p0_filt_q, q0_filt_q;
    logic filtered_q;

    sicore_video_codec_tile dut (.*);
    always #5 clk = ~clk;

    initial begin
        @(posedge clk); rst_n = 1; ref_we = 1;
        ref_slot = 0; ref0 = 10;  ref1 = 20;  ref2 = 30;  ref3 = 40;  @(posedge clk);
        ref_slot = 1; ref0 = 100; ref1 = 110; ref2 = 120; ref3 = 130; @(posedge clk);
        ref_slot = 2; ref0 = 98;  ref1 = 115; ref2 = 118; ref3 = 132; @(posedge clk);
        ref_slot = 3; ref0 = 200; ref1 = 210; ref2 = 220; ref3 = 230; @(posedge clk);
        ref_we = 0; en = 1;
        cur0 = 104; cur1 = 112; cur2 = 122; cur3 = 128; q_sh = 0;
        p1 = 90; p0 = 96; q0 = 116; q1 = 122; beta = 32;
        @(posedge clk);
        @(posedge clk);
        #1;
        if (best_mv_q !== 2'd1 || best_sad_q !== 10'd10 || res0_q !== 8'sd4 ||
            c0_q !== 8'sd1 || c1_q !== 8'sd3 || !filtered_q || p0_filt_q !== 8'd102 || q0_filt_q !== 8'd110) begin
            $display("FAIL: mv=%0d sad=%0d res=%0d c=%0d,%0d,%0d,%0d db=%0d,%0d,%0d",
                best_mv_q, best_sad_q, res0_q, c0_q, c1_q, c2_q, c3_q, p0_filt_q, q0_filt_q, filtered_q);
            $fatal(1);
        end
        $display("PASS: SiCore-VideoCodecTile (SAD mv=1 sad=10 + H264/AV1 C4 DCT + Deblock 102/110 PASS)!");
        $finish;
    end
endmodule
