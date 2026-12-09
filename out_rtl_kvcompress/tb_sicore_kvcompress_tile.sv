// Self-checking testbench for SiCore-KvCompressTile (Icarus Verilog 13.0 & Verilator 5.054)
module tb_sicore_kvcompress_tile;
    logic        clk, rst_n, kv_push, use_evict_slot, sink_lock, attn_update;
    logic [31:0] kv_in_flat, attn_hit_flat, imp_flat_q, deq_out_flat_q;
    logic [1:0]  wslot_override, rslot, evict_slot;
    logic [7:0]  init_imp, evict_score;
    logic [2:0]  quant_exp3, read_exp3_q;

    sicore_kvcompress_tile dut (.*);

    task automatic tick();
        begin
            clk = 1'b0; #5;
            clk = 1'b1; #5;
            clk = 1'b0; #5;
        end
    endtask

    initial begin
        clk = 0; rst_n = 0; kv_push = 0; use_evict_slot = 0; sink_lock = 1; attn_update = 0;
        kv_in_flat = 32'd0; attn_hit_flat = 32'd0; wslot_override = 2'd0; rslot = 2'd0; init_imp = 8'd16;
        tick();
        rst_n = 1;

        // Fill 4 slots (Slot 0 = Attention Sink with lowest imp=5, Slot 2 = imp=10)
        kv_push = 1; use_evict_slot = 0;
        wslot_override = 2'd0; init_imp = 8'd5;  kv_in_flat = {-8'sd48, 8'sd64, -8'sd96, 8'sd112}; tick();
        wslot_override = 2'd1; init_imp = 8'd40; kv_in_flat = {-8'sd8,  8'sd12, -8'sd16, 8'sd24};  tick();
        wslot_override = 2'd2; init_imp = 8'd10; kv_in_flat = {-8'sd16, 8'sd32, -8'sd48, 8'sd56};  tick();
        wslot_override = 2'd3; init_imp = 8'd80; kv_in_flat = {-8'sd4,  8'sd6,  -8'sd10, 8'sd12};  tick();
        kv_push = 0;

        // Push 5th token with sink_lock=1 -> MUST protect Slot 0 and evict Slot 2!
        use_evict_slot = 1; init_imp = 8'd25;
        kv_in_flat = {-8'sd32, 8'sd48, -8'sd80, 8'sd96};
        #1;
        if (evict_slot !== 2'd2) begin $display("FAIL: expected evict=2 got=%d", evict_slot); $fatal(1); end
        kv_push = 1; tick(); kv_push = 0;

        // Verify Sink Slot 0 intact & evicted Slot 2 updated cleanly!
        rslot = 2'd0; tick();
        if (deq_out_flat_q !== {-8'sd48, 8'sd64, -8'sd96, 8'sd112}) begin
            $display("FAIL: Sink0 corrupted %h", deq_out_flat_q); $fatal(1);
        end
        rslot = 2'd2; tick();
        if (deq_out_flat_q !== {-8'sd32, 8'sd48, -8'sd80, 8'sd96} || imp_flat_q !== {8'd80, 8'd25, 8'd40, 8'd5}) begin
            $display("FAIL: Slot2/imp mismatch deq=%h imp=%h", deq_out_flat_q, imp_flat_q); $fatal(1);
        end

        $display("PASS: SiCore-KvCompressTile (Sink0 Protected + H2O Evict=2 + 4b Shift-Q/DQ Exact)!");
        $finish;
    end
endmodule
