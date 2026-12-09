// Auto-generated self-checking testbench for SiCore-MemPhyTile (Verilator & Icarus Verilog)
module tb_sicore_memphy_tile;
    logic        clk = 0, rst_n = 0;
    logic [7:0]  tx_data = 8'h00;
    logic [12:0] wire_fault_mask = 13'd0;
    logic [15:0] ucie_flit = 16'hA55A;
    logic [7:0]  ucie_rx_crc = 8'hD8;
    logic        req_valid = 0, temp_hot = 0;
    logic [1:0]  bank_sel = 2'd0;
    logic [3:0]  req_row = 4'd0;

    logic [12:0] ecc_codeword;
    logic [7:0]  rx_data, ucie_calc_crc, hit_cnt_q, miss_cnt_q;
    logic [3:0]  ecc_syndrome, sec_cnt_q;
    logic        ecc_sec, ecc_ded, ucie_crc_err;
    logic        row_hit, row_miss, precharge_req, activate_req;
    logic        ded_alert_q, scrub_req, clk_div2_en;

    sicore_memphy_tile dut (.*);

    task automatic tick;
        #5 clk = 1; #5 clk = 0;
    endtask

    initial begin
        rst_n = 0; tick(); rst_n = 1;

        // 1. Inject 1-bit wire flips on 4 bytes + exercise 4-bank open-page scheduler
        tx_data = 8'h60; wire_fault_mask = 13'd1 << 3;  req_valid = 1; bank_sel = 0; req_row = 5; #1;
        if (rx_data !== 8'h60 || !ecc_sec || ecc_ded || !row_miss) $fatal(1, "SEC #0 fail");
        tick();

        tx_data = 8'hB0; wire_fault_mask = 13'd1 << 7;  req_valid = 1; bank_sel = 0; req_row = 5; #1;
        if (rx_data !== 8'hB0 || !ecc_sec || !row_hit) $fatal(1, "SEC #1 / hit fail");
        tick();

        tx_data = 8'h30; wire_fault_mask = 13'd1 << 10; req_valid = 1; bank_sel = 0; req_row = 9; #1;
        if (rx_data !== 8'h30 || !ecc_sec || !precharge_req) $fatal(1, "SEC #2 / conflict fail");
        tick();

        tx_data = 8'hE0; wire_fault_mask = 13'd1 << 12; req_valid = 1; bank_sel = 1; req_row = 2; #1;
        if (rx_data !== 8'hE0 || !ecc_sec) $fatal(1, "SEC #3 fail");
        tick();

        req_valid = 0; #1;
        if (!scrub_req || sec_cnt_q !== 4'd4 || hit_cnt_q !== 8'd1 || miss_cnt_q !== 8'd3)
            $fatal(1, "Telemetry/scrub mismatch");

        // 2. UCIe CRC-8 clean + 1-bit flit error catch
        if (ucie_crc_err || ucie_calc_crc !== 8'hD8) $fatal(1, "CRC clean fail");
        ucie_flit = 16'hA51A; #1;
        if (!ucie_crc_err) $fatal(1, "CRC catch fail");

        // 3. Double-bit flip -> DED alert + clk_div2_en
        tx_data = 8'h5A; wire_fault_mask = (13'd1 << 3) | (13'd1 << 9); #1;
        if (!ecc_ded || ecc_sec) $fatal(1, "DED comb fail");
        tick();
        wire_fault_mask = 13'd0; #1;
        if (!ded_alert_q || !clk_div2_en) $fatal(1, "DED latch/throttle fail");

        $display("PASS: SiCore-MemPhyTile (4/4 SEC + DED Throttle + UCIe CRC8 0x%02X + 4-Bank Sched PASS)!", ucie_calc_crc);
        $finish;
    end
endmodule
