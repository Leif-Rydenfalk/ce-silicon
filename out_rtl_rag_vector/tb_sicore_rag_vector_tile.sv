// Auto-generated self-checking testbench for SiCore-RagVectorTile (Verilator & Icarus Verilog)
module tb_sicore_rag_vector_tile;
    logic        clk = 0, rst_n = 0, en = 0, sig_we = 0, bloom_clear = 0, bloom_ins = 0;
    logic [1:0]  sig_addr = 2'd0;
    logic [15:0] sig_in = 16'd0, q_bits = 16'hA5A5, doc_id = 16'h1234;

    logic [4:0]  d0_q, d1_q, d2_q, d3_q, best1_d_q, best2_d_q;
    logic [1:0]  best1_id_q, best2_id_q;
    logic        bloom_hit;
    logic [7:0]  bloom_lo8;

    sicore_rag_vector_tile dut (.*);

    task automatic tick;
        #5 clk = 1; #5 clk = 0;
    endtask

    initial begin
        rst_n = 0; tick(); rst_n = 1;
        // Program 4 binary signatures
        sig_we = 1;
        sig_addr = 2'd0; sig_in = 16'hFFFF; tick();
        sig_addr = 2'd1; sig_in = 16'hA5A5; tick();
        sig_addr = 2'd2; sig_in = 16'hA5A4; tick();
        sig_addr = 2'd3; sig_in = 16'h0000; tick();
        sig_we = 0;

        // Bloom test: empty miss -> insert -> guaranteed hit
        #1;
        if (bloom_hit) $fatal(1, "Empty Bloom false positive!");
        bloom_ins = 1; tick(); bloom_ins = 0; #1;
        if (!bloom_hit) $fatal(1, "Bloom false negative!");

        // Cycle 1: Hamming distances [8, 0, 1, 8]
        en = 1; tick(); #1;
        if (d0_q !== 5'd8 || d1_q !== 5'd0 || d2_q !== 5'd1 || d3_q !== 5'd8)
            $fatal(1, "Hamming fail: [%0d,%0d,%0d,%0d]", d0_q, d1_q, d2_q, d3_q);

        // Cycle 2: Top-2 Rerank -> (1, 0) and (2, 1)
        tick(); #1;
        if (best1_id_q !== 2'd1 || best1_d_q !== 5'd0 || best2_id_q !== 2'd2 || best2_d_q !== 5'd1)
            $fatal(1, "Top2 fail: (%0d,%0d) (%0d,%0d)", best1_id_q, best1_d_q, best2_id_q, best2_d_q);

        $display("PASS: SiCore-RagVectorTile (Hamming=[8,0,1,8] | Top2=(%0d:%0d,%0d:%0d) | Bloom=HIT PASS)!",
                 best1_id_q, best1_d_q, best2_id_q, best2_d_q);
        $finish;
    end
endmodule
