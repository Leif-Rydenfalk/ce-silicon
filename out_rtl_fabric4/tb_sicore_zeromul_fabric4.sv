// Self-checking testbench for SiCore-ZeroMulFabric4 (Icarus Verilog 13.0 & Verilator 5.054)
module tb_sicore_zeromul_fabric4;
    logic         clk, rst_n;
    logic [127:0] tile_in_flat;
    logic [7:0]   tile_dst_flat;
    logic [3:0]   tile_req, ring_fwd_en, diag_fwd_en, bcast_req;
    logic [31:0]  bcast_flit;
    logic [1:0]   bcast_dst, win_tok_id, eos_id;
    logic         all_reduce_en, step_tok;
    logic [3:0]   r_valid_q, pos_q, causal_mask;
    logic [7:0]   r_dst_flat;
    logic [127:0] r_out_flat;
    logic         halted_q;

    sicore_zeromul_fabric4 dut (.*);

    task automatic tick();
        begin
            clk = 1'b0; #5;
            clk = 1'b1; #5;
            clk = 1'b0; #5;
        end
    endtask

    initial begin
        clk = 0; rst_n = 0;
        tile_in_flat = 128'd0; tile_dst_flat = 8'd0;
        tile_req = 4'd0; ring_fwd_en = 4'd0; diag_fwd_en = 4'd0; bcast_req = 4'd0;
        bcast_flit = 32'd0; bcast_dst = 2'd0;
        all_reduce_en = 0; step_tok = 0; win_tok_id = 2'd0; eos_id = 2'd3;
        tick();
        rst_n = 1;

        // 1) Inject flit [12, -24, 36, 100] at Tile 0 (dst = 2)
        tile_in_flat[31:0] = {8'sd100, 8'sd36, -8'sd24, 8'sd12};
        tile_dst_flat[1:0] = 2'd2;
        tile_req = 4'b0001;
        tick();
        tile_req = 4'b0000;
        if (r_out_flat[31:0] !== {8'sd100, 8'sd36, -8'sd24, 8'sd12}) begin
            $display("FAIL: Hop 0 mismatch"); $fatal(1);
        end

        // 2) Simultaneously forward Ring (0->1) and Diagonal shortcut (0->2)
        ring_fwd_en = 4'b0010;
        diag_fwd_en = 4'b0100;
        tick();
        ring_fwd_en = 4'b0000;
        diag_fwd_en = 4'b0000;
        if (r_out_flat[63:32] !== {8'sd100, 8'sd36, -8'sd24, 8'sd12} ||
            r_out_flat[95:64] !== {8'sd100, 8'sd36, -8'sd24, 8'sd12}) begin
            $display("FAIL: Ring/Diag hop mismatch"); $fatal(1);
        end

        // 3) Inline SHARP/SwarmX All-Reduce at Router 2: [8, 30, -16, 50] + [12, -24, 36, 100] = [20, 6, 20, 127]
        tile_in_flat[95:64] = {8'sd50, -8'sd16, 8'sd30, 8'sd8};
        ring_fwd_en = 4'b0100;
        all_reduce_en = 1'b1;
        tick();
        ring_fwd_en = 4'b0000;
        all_reduce_en = 1'b0;
        if (r_out_flat[95:64] !== {8'sd127, 8'sd20, 8'sd6, 8'sd20}) begin
            $display("FAIL: In-Network All-Reduce mismatch got=%h", r_out_flat[95:64]); $fatal(1);
        end

        // 4) Global AutoReg position & <EOS> auto-halt sync
        step_tok = 1'b1; win_tok_id = 2'd2; tick();
        win_tok_id = 2'd3; tick();
        step_tok = 1'b0;
        if (pos_q !== 4'd1 || causal_mask !== 4'b0011 || halted_q !== 1'b1) begin
            $display("FAIL: Global AutoReg mismatch pos=%d mask=%b halt=%b", pos_q, causal_mask, halted_q);
            $fatal(1);
        end

        $display("PASS: SiCore-ZeroMulFabric4 (2x2 Torus + SHARP All-Reduce [20,6,20,127] + Global AutoReg HALT=1)!");
        $finish;
    end
endmodule
