// Self-checking testbench for SiCore-SoCCtrlTile (Icarus Verilog 13.0 & Verilator 5.054)
module tb_sicore_soc_ctrl_tile;
    logic        clk, rst_n, cmd_enq, cmd_deq, dma_start;
    logic [15:0] cmd_in, cmd_out;
    logic [11:0] dma_base, dma_stride, dma_cur_addr_q;
    logic [3:0]  dma_burst_len, dma_rem_cnt_q, tile_done, fault_mask, barrier_arrive_q;
    logic [2:0]  cmd_count_q;
    logic        cmd_full, cmd_empty, dma_busy_q, dma_done_pulse, barrier_release;

    sicore_soc_ctrl_tile dut (.*);

    task automatic tick();
        begin
            clk = 1'b0; #5;
            clk = 1'b1; #5;
            clk = 1'b0; #5;
        end
    endtask

    initial begin
        clk = 0; rst_n = 0; cmd_enq = 0; cmd_deq = 0; dma_start = 0;
        cmd_in = 16'd0; dma_base = 12'd0; dma_stride = 12'd0; dma_burst_len = 4'd0;
        tile_done = 4'd0; fault_mask = 4'b1000; // Tile 3 dead/harvested
        tick();
        rst_n = 1;

        // 1) Command FIFO enqueue/dequeue
        cmd_in = 16'hA55A; cmd_enq = 1; tick(); cmd_enq = 0;
        if (cmd_out !== 16'hA55A || cmd_count_q !== 3'd1) begin $display("FAIL fifo"); $fatal(1); end
        cmd_deq = 1; tick(); cmd_deq = 0;
        if (!cmd_empty) begin $display("FAIL fifo empty"); $fatal(1); end

        // 2) Strided DMA burst: 0x100 -> 0x120 -> 0x140
        dma_base = 12'h100; dma_stride = 12'h020; dma_burst_len = 4'd3;
        dma_start = 1; tick(); dma_start = 0;
        if (dma_cur_addr_q !== 12'h100) begin $display("FAIL dma0"); $fatal(1); end
        tick();
        if (dma_cur_addr_q !== 12'h120) begin $display("FAIL dma1"); $fatal(1); end
        tick();
        if (dma_cur_addr_q !== 12'h140 || !dma_done_pulse) begin $display("FAIL dma2"); $fatal(1); end

        // 3) Fault-tolerant Barrier (Tile 3 dead -> Tiles 0,1,2 release & auto-clear!)
        tile_done = 4'b0011; tick();
        tile_done = 4'b0100; #1;
        if (!barrier_release) begin $display("FAIL barrier release"); $fatal(1); end
        tick(); tile_done = 4'b0000; #1;
        if (barrier_arrive_q !== 4'b0000) begin $display("FAIL barrier clear"); $fatal(1); end

        $display("PASS: SiCore-SoCCtrlTile (FIFO=0xA55A | DMA 0x100/0x120/0x140 | Fault-Masked Barrier PASS)!");
        $finish;
    end
endmodule
