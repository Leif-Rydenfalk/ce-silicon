// Self-checking testbench for SiCore-GenomeAlignTile
module tb_genome_align;
    logic clk = 0, rst_n = 0, en = 0;
    logic [7:0] kmer_in, hd0, hd1, hd2, hd3, hu0, hu1, hu2, hu3, hl0, hl1, hl2, hl3;
    logic [1:0] q0, q1, q2, q3, r0, r1, r2, r3;
    logic [3:0] match_sc, mismatch_pen, gap_pen;
    logic [5:0] p0, p1, p2, p3, q_thresh;
    logic [7:0] revcomp_q, canon_q, h0_q, h1_q, h2_q, h3_q, max_score_q;
    logic [5:0] seed_hash_q;
    logic [1:0] best_cell_q;
    logic [3:0] hq_mask_q;
    logic [2:0] hq_cnt_q;
    logic is_rc_q, read_pass_q;

    sicore_genome_align_tile dut (.*);
    always #5 clk = ~clk;

    initial begin
        kmer_in = 8'hD2;
        q0 = 2'd0; q1 = 2'd1; q2 = 2'd2; q3 = 2'd3;
        r0 = 2'd0; r1 = 2'd1; r2 = 2'd0; r3 = 2'd3;
        hd0 = 8'd14; hd1 = 8'd22; hd2 = 8'd18; hd3 = 8'd30;
        hu0 = 8'd10; hu1 = 8'd15; hu2 = 8'd24; hu3 = 8'd12;
        hl0 = 8'd8;  hl1 = 8'd12; hl2 = 8'd10; hl3 = 8'd14;
        match_sc = 4'd4; mismatch_pen = 4'd3; gap_pen = 4'd2;
        p0 = 6'd36; p1 = 6'd32; p2 = 6'd15; p3 = 6'd38; q_thresh = 6'd20;
        @(posedge clk); rst_n = 1; en = 1;
        @(posedge clk);
        #1;
        if (revcomp_q !== 8'h78 || canon_q !== 8'h78 || !is_rc_q ||
            h0_q !== 8'd18 || h1_q !== 8'd26 || h2_q !== 8'd22 || h3_q !== 8'd34 ||
            max_score_q !== 8'd34 || best_cell_q !== 2'd3 ||
            hq_mask_q !== 4'b1011 || hq_cnt_q !== 3'd3 || !read_pass_q) begin
            $display("FAIL: rc=%h can=%h h=%0d,%0d,%0d,%0d max=%0d@%0d hq=%b/%0d", revcomp_q, canon_q, h0_q, h1_q, h2_q, h3_q, max_score_q, best_cell_q, hq_mask_q, hq_cnt_q);
            $fatal(1);
        end
        // Feed revcomp(0xD2) = 0x78 and verify identical canonical k-mer!
        kmer_in = 8'h78;
        @(posedge clk);
        #1;
        if (canon_q !== 8'h78 || is_rc_q !== 1'b0) begin
            $display("FAIL STRAND INV: can=%h is_rc=%0d", canon_q, is_rc_q);
            $fatal(1);
        end
        $display("PASS: SiCore-GenomeAlignTile (Watson-Crick canon=78 + SW4 max=34@3 + Phred 3/4 PASS)!");
        $finish;
    end
endmodule
