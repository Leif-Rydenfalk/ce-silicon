// Self-checking testbench for SiCore-CompressLzTile
module tb_compress_lz;
    logic clk, rst_n, en, dict_we, dict_valid, crc_clear;
    logic [1:0]  dict_slot;
    logic [15:0] dict_sym, sym_in, expected_crc;
    logic [7:0]  x0, x1, x2, x3, prev0, data_byte;
    logic        match_hit_q, crc_match_q;
    logic [1:0]  match_dist_q;
    logic [15:0] literal_sym_q, crc_q;
    logic [7:0]  zz0_q, zz1_q, zz2_q, zz3_q;
    logic [3:0]  zero_mask_q;
    logic [2:0]  small_cnt_q;

    sicore_compress_lz_tile dut (.*);
    initial clk = 1'b0;
    always #5 clk = ~clk;

    initial begin
        rst_n = 0; en = 0; dict_we = 0; dict_valid = 1; crc_clear = 0;
        dict_slot = 0; dict_sym = 0; sym_in = 16'hCAFE; expected_crc = 16'hB915;
        x0 = 8'd100; x1 = 8'd100; x2 = 8'd99; x3 = 8'd102; prev0 = 8'd100; data_byte = 8'h41;
        @(posedge clk); rst_n = 1; dict_we = 1;
        dict_slot = 0; dict_sym = 16'h4142; @(posedge clk);
        dict_slot = 1; dict_sym = 16'hCAFE; @(posedge clk);
        dict_slot = 2; dict_sym = 16'hCAFE; @(posedge clk);
        dict_slot = 3; dict_sym = 16'h1234; @(posedge clk);
        dict_we = 0; en = 1; crc_clear = 1;
        @(posedge clk);
        #1;
        if (!match_hit_q || match_dist_q !== 2'd1 || literal_sym_q !== 16'hCAFE ||
            zz0_q !== 8'd0 || zz1_q !== 8'd0 || zz2_q !== 8'd1 || zz3_q !== 8'd6 ||
            zero_mask_q !== 4'b0011 || small_cnt_q !== 3'd4 || crc_q !== 16'hB915 || !crc_match_q) begin
            $display("FAIL C1: hit=%0d dist=%0d zz=%0d,%0d,%0d,%0d zm=%b sc=%0d crc=%h ok=%0d",
                match_hit_q, match_dist_q, zz0_q, zz1_q, zz2_q, zz3_q, zero_mask_q, small_cnt_q, crc_q, crc_match_q);
            $fatal(1);
        end
        crc_clear = 0; data_byte = 8'h42; expected_crc = 16'h4B74; sym_in = 16'hBEEF;
        @(posedge clk);
        #1;
        if (match_hit_q !== 1'b0 || crc_q !== 16'h4B74 || !crc_match_q) begin
            $display("FAIL C2: hit=%0d crc=%h ok=%0d", match_hit_q, crc_q, crc_match_q);
            $fatal(1);
        end
        $display("PASS: SiCore-CompressLzTile (LZ77 hit@1 + ZigZag=[0,0,1,6] + CRC16=B915->4B74 PASS)!");
        $finish;
    end
endmodule
