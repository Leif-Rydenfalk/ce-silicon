// Auto-generated self-checking testbench for SiCore-PageMmuTile (Verilator & Icarus Verilog)
module tb_sicore_pagemmu_tile;
    logic       clk = 0, rst_n = 0;
    logic [7:0] x0 = 8'h60, x1 = 8'h00, x2 = 8'hB0, x3 = 8'h30;
    logic       cam_insert_en = 0;
    logic [1:0] cam_insert_slot = 2'd0;
    logic [7:0] cam_insert_hash = 8'd0, cam_lookup_hash = 8'd0;
    logic [5:0] cam_insert_page = 6'd0;
    logic       admit_en = 0, admit_is_prefill = 0, step_done = 0;
    logic [3:0] admit_len = 4'd0;

    logic [3:0] nz_mask, cam_valid_mask, active_mask_q, sched_rem_toks;
    logic [2:0] nz_count;
    logic [7:0] y0, y1, y2, y3;
    logic [1:0] idx0, idx1, idx2, idx3, cam_hit_slot, sched_slot, admit_slot;
    logic [5:0] cam_hit_page;
    logic       cam_hit, sched_valid, sched_is_decode, free_available, retire_pulse;

    sicore_pagemmu_tile dut (.*);

    task automatic tick;
        #5 clk = 1; #5 clk = 0;
    endtask

    initial begin
        rst_n = 0; tick(); rst_n = 1;

        // 1. ZeroSkipPack4: [0x60, 0x00, 0xB0, 0x30] -> nz_count=3, [0x60, 0xB0, 0x30, 0x00], idx=[0,2,3,0]
        #1;
        if (nz_count !== 3'd3 || y0 !== 8'h60 || y1 !== 8'hB0 || y2 !== 8'h30 || y3 !== 8'h00)
            $fatal(1, "ZeroSkipPack4 value fail");
        if (idx0 !== 2'd0 || idx1 !== 2'd2 || idx2 !== 2'd3 || idx3 !== 2'd0)
            $fatal(1, "ZeroSkipPack4 idx fail");

        // 2. RadixPrefixCam4 insert + 1-cycle hit
        cam_insert_en = 1; cam_insert_slot = 2'd1; cam_insert_hash = 8'hA7; cam_insert_page = 6'h2A;
        tick();
        cam_insert_en = 0; cam_lookup_hash = 8'hA7; #1;
        if (!cam_hit || cam_hit_slot !== 2'd1 || cam_hit_page !== 6'h2A)
            $fatal(1, "RadixPrefixCam4 hit fail");

        // 3. ContBatchSched4 decode-first + auto-retire
        admit_en = 1; admit_is_prefill = 1; admit_len = 4'd2; tick();
        admit_is_prefill = 0; admit_len = 4'd1; tick();
        admit_en = 0; #1;
        if (!sched_valid || !sched_is_decode || sched_slot !== 2'd1)
            $fatal(1, "ContBatchSched4 decode-first fail");
        step_done = 1; #1;
        if (!retire_pulse) $fatal(1, "ContBatchSched4 retire fail");
        tick();
        step_done = 0; #1;
        if (active_mask_q !== 4'b0001 || sched_slot !== 2'd0)
            $fatal(1, "ContBatchSched4 post-retire fail");

        $display("PASS: SiCore-PageMmuTile (ZeroSkip 3/4 + RadixCAM 0x2A + ContBatch Decode-First/Retire PASS)!");
        $finish;
    end
endmodule
