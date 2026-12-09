// Self-checking testbench for SiCore-DspRadarTile
module tb_dsp_radar;
    logic clk = 0, rst_n = 0, en = 0;
    logic signed [7:0] si0, si1, si2, si3, sq0, sq1, sq2, sq3;
    logic [1:0] c0, c1, c2, c3, sh_out, alpha_sel;
    logic [7:0] r0, r1, r2, r3, noise_floor;
    logic signed [7:0] filt_i_q, filt_q_q;
    logic [7:0] mag_q, noise_avg_q, thresh_q, snr_margin_q;
    logic [2:0] oct_q;
    logic detect_q;

    sicore_dsp_radar_tile dut (.*);
    always #5 clk = ~clk;

    initial begin
        si0 = 8'sd40; si1 = 8'sd40; si2 = 8'sd40; si3 = -8'sd40;
        sq0 = 8'sd30; sq1 = 8'sd30; sq2 = 8'sd30; sq3 = -8'sd30;
        c0 = 2'b01; c1 = 2'b01; c2 = 2'b01; c3 = 2'b10; sh_out = 2'b01;
        r0 = 8'd20; r1 = 8'd24; r2 = 8'd16; r3 = 8'd20; alpha_sel = 2'b10; noise_floor = 8'd10;
        @(posedge clk); rst_n = 1; en = 1;
        repeat (3) @(posedge clk);
        #1;
        if (filt_i_q !== 8'sd80 || filt_q_q !== 8'sd60 || mag_q !== 8'd102 || !detect_q || thresh_q !== 8'd40 || snr_margin_q !== 8'd62) begin
            $display("FAIL TARGET: fi=%0d fq=%0d mag=%0d det=%0d th=%0d snr=%0d", filt_i_q, filt_q_q, mag_q, detect_q, thresh_q, snr_margin_q);
            $fatal(1);
        end
        // Verify MTI static-clutter canceler [+1,-1,0,0] nulls constant clutter!
        si0 = 8'sd95; si1 = 8'sd95; si2 = 8'sd95; si3 = 8'sd95;
        sq0 = -8'sd80; sq1 = -8'sd80; sq2 = -8'sd80; sq3 = -8'sd80;
        c0 = 2'b01; c1 = 2'b10; c2 = 2'b00; c3 = 2'b00; sh_out = 2'b00;
        repeat (3) @(posedge clk);
        #1;
        if (mag_q !== 8'd0 || detect_q !== 1'b0) begin
            $display("FAIL MTI CLUTTER: mag=%0d det=%0d", mag_q, detect_q);
            $fatal(1);
        end
        $display("PASS: SiCore-DspRadarTile (Barker4 mag=102 CFAR det=1 snr=62 + MTI Clutter Null PASS)!");
        $finish;
    end
endmodule
