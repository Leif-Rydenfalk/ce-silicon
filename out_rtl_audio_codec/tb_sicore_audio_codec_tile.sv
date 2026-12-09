// Auto-generated self-checking testbench for SiCore-AudioCodecTile (Verilator & Icarus Verilog)
module tb_sicore_audio_codec_tile;
    logic              clk = 0, rst_n = 0, en = 0, pre_emph_en = 0, cb_we = 0;
    logic [1:0]        cb_addr = 2'd0;
    logic signed [7:0] x0 = 8'sd76, x1 = 8'sd84, x2 = -8'sd76, x3 = -8'sd84;
    logic signed [7:0] cb_v0 = 0, cb_v1 = 0, cb_v2 = 0, cb_v3 = 0;
    logic [7:0]        vad_thresh = 8'd40;

    logic signed [7:0] f0_q, f1_q, f2_q, f3_q;
    logic [1:0]        code_id_q, zcr_q;
    logic [9:0]        dist_min_q;
    logic signed [7:0] res0_q, res1_q, res2_q, res3_q;
    logic [7:0]        energy_q;
    logic              voice_active_q;

    sicore_audio_codec_tile dut (.*);

    task automatic tick;
        #5 clk = 1; #5 clk = 0;
    endtask

    initial begin
        rst_n = 0; tick(); rst_n = 1;
        // Load 4 RVQ centroids
        cb_we = 1;
        cb_addr = 2'd0; cb_v0 = 8'sd80;  cb_v1 = 8'sd0;  cb_v2 = 8'sd0;   cb_v3 = 8'sd0;  tick();
        cb_addr = 2'd1; cb_v0 = 8'sd0;   cb_v1 = 8'sd80; cb_v2 = 8'sd0;   cb_v3 = 8'sd0;  tick();
        cb_addr = 2'd2; cb_v0 = 8'sd0;   cb_v1 = 8'sd0;  cb_v2 = 8'sd80;  cb_v3 = 8'sd0;  tick();
        cb_addr = 2'd3; cb_v0 = -8'sd60; cb_v1 = 8'sd40; cb_v2 = -8'sd20; cb_v3 = 8'sd10; tick();
        cb_we = 0;

        // Cycle 1: WHT-4 ([0, 80, 0, -4]) + VAD (energy=80, zcr=1, active=1)
        en = 1; tick(); #1;
        if (f0_q !== 8'sd0 || f1_q !== 8'sd80 || f2_q !== 8'sd0 || f3_q !== -8'sd4)
            $fatal(1, "WHT-4 fail: [%0d,%0d,%0d,%0d]", f0_q, f1_q, f2_q, f3_q);
        if (energy_q !== 8'd80 || zcr_q !== 2'd1 || !voice_active_q)
            $fatal(1, "VAD fail: e=%0d zcr=%0d act=%0b", energy_q, zcr_q, voice_active_q);

        // Cycle 2: RVQ Stage 1 latches (d_q, sr_q); Cycle 3: Stage 2 latches code_id=1, dist_min=4, res=[0, 0, 0, -4]
        tick(); tick(); #1;
        if (code_id_q !== 2'd1 || dist_min_q !== 10'd4 || res3_q !== -8'sd4)
            $fatal(1, "RVQ fail: id=%0d dist=%0d res3=%0d", code_id_q, dist_min_q, res3_q);

        $display("PASS: SiCore-AudioCodecTile v2 (WHT4=[%0d,%0d,%0d,%0d] | RVQ id=%0d dist=%0d res3=%0d | VAD e=%0d zcr=%0d PASS)!",
                 f0_q, f1_q, f2_q, f3_q, code_id_q, dist_min_q, res3_q, energy_q, zcr_q);
        $finish;
    end
endmodule
